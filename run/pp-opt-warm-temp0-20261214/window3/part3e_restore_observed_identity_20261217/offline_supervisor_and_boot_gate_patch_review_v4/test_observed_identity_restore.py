import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import observed_identity_restore as restore

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('existing_guard', HERE.parents[1] / 'five_leg_stop_recovery_boundary.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
LIB = '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib'


class OfflineRestore(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix='fixture-', dir=HERE)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.proc = self.root / 'proc'
        self.state = self.root / 'supervisor.json'
        self.lock = self.root / 'supervisor.lock'
        self.lock.touch()
        self.launcher = self.root / 'launcher.sh'
        self.supervisor = self.root / 'pair_supervisor.py'
        self.config = self.root / 'prod.json'
        self.engine = self.root / 'pin/rpcw-hip/strata'
        self.server = self.root / 'work/serve/server.py'
        self.sockets = [str(self.root / f'sock{i}') for i in range(2)]
        for name, value in (('STATE', self.state), ('LOCK', self.lock), ('PRODUCTION_SOCKETS', tuple(self.sockets))):
            binding = patch.object(restore, name, value)
            binding.start()
            self.addCleanup(binding.stop)
        boot = self.proc / 'sys/kernel/random/boot_id'
        boot.parent.mkdir(parents=True)
        boot.write_text('fixture-boot-id')
        self.engine.parent.mkdir(parents=True)
        self.engine.write_bytes(b'capture binary')
        self.launcher.write_text('captured launcher')
        self.supervisor.write_text('not executable; digest fixture only')
        self.config.write_text(json.dumps({'exe': str(self.engine), 'model_name': restore.MODEL,
            'expert_helper_socket': self.sockets[0], 'expert_helper_socket2': self.sockets[1],
            'env': {'STRATA_PREFILL_HELPER': '1', 'STRATA_PREFILL_CPU_SHARE': 'auto', 'STRATA_DFLASH_SAMPLED': '1'}}))
        self.host = restore.HostReads(self.state, self.proc, self.supervisor)
        self.publish(2, 10, LIB + ':' + LIB)
        self.approval = {role: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                         for role, path in [('launcher', self.launcher), ('config', self.config), ('engine', self.engine)]}
        self.health_value = {'status': 200, 'model': restore.MODEL,
                             'body': json.dumps({'status': 'ok', 'service': 'strata', 'model': restore.MODEL, 'loaded': True})}
        self.health = Mock(return_value=self.health_value)
        self.probe = Mock(return_value=self.health_value)
        self.sockets_read = Mock(return_value={'exists': True, 'accepts': True})
        self.quiet = Mock(return_value=True)
        self.stop = Mock(return_value=0)
        self.stop_captured = Mock(side_effect=self.stop_fixture)
        self.delay = Mock()
        self.launch = Mock(side_effect=self.launch_fixture)
        self.workload = Mock(side_effect=lambda recover: recover())
        self.capture_file = self.root / 'test.capture.json'
        self.restore_file = self.root / 'test.restore.json'
        original = restore.CONTINUITY_SHA256
        restore.CONTINUITY_SHA256 = hashlib.sha256(self.supervisor.read_bytes()).hexdigest()
        self.addCleanup(setattr, restore, 'CONTINUITY_SHA256', original)
        self.recovery_entries = 0
        self.guard_entries = 0
        self.guard = types.SimpleNamespace(run_with_stop_recovery=self.counted_guard)

    def counted_guard(self, *, standalone_stop, independent_quiet, invoke_runner, checked_restore):
        self.guard_entries += 1

        def counted_recovery():
            self.recovery_entries += 1
            return checked_restore()

        return guard.run_with_stop_recovery(standalone_stop=standalone_stop, independent_quiet=independent_quiet,
                                            invoke_runner=invoke_runner, checked_restore=counted_recovery)

    def publish(self, generation, pid, lib):
        paths = (self.supervisor, self.launcher, self.root / 'helper', self.server, self.engine)
        cmds = [
            ['/usr/bin/python3', str(self.supervisor), 'run', '--launcher', str(self.launcher), '--config',
             str(self.config), '--state', str(self.state), '--lock', str(self.lock), '--socket', self.sockets[0], '--socket', self.sockets[1]],
            ['/bin/bash', str(self.launcher), '--pair-child'],
            [str(paths[2]), '--socket', self.sockets[0], '--socket2', self.sockets[1]],
            ['/usr/bin/python3', str(self.server), '--config', str(self.config), '--port', '8009'],
            [str(self.engine), 'serve'],
        ]
        env = {'PATH': '/usr/bin:/bin', 'HOME': '/home/fixture'}
        state = {'generation': generation, 'state': 'attached'}
        for offset, role in enumerate(restore.ROLES):
            role_pid = pid + offset
            directory = self.proc / str(role_pid)
            directory.mkdir(exist_ok=True)
            state[f'{role}_pid'] = role_pid
            ticks = role_pid * 10
            if role in restore.START_FIELDS:
                state[f'{role}_start'] = str(ticks)
            parent = {'supervisor': 1, 'launcher': pid, 'helper': pid + 1, 'server': pid + 1, 'engine': pid + 3}[role]
            (directory / 'stat').write_text(f'{role_pid} (fixture ) process) S {parent} ' + '0 ' * 17 + str(ticks) + '\n')
            (directory / 'exe').symlink_to(paths[offset])
            (directory / 'cmdline').write_bytes(b'\0'.join(os.fsencode(arg) for arg in cmds[offset]) + b'\0')
            values = dict(env)
            if role in ('server', 'engine'):
                values.update(LD_LIBRARY_PATH=LIB if role == 'server' else lib, HSA_OVERRIDE_GFX_VERSION='9.0.6')
            if role == 'engine':
                values.update(json.loads(self.config.read_bytes())['env'])
            (directory / 'environ').write_bytes(b''.join(os.fsencode(f'{k}={v}') + b'\0' for k, v in values.items()))
        self.state.write_text(json.dumps(state))

    def stop_fixture(self, *, scope, identities):
        self.assertEqual(scope['generation'], 2)
        self.assertEqual(set(identities), set(restore.ROLES))
        receipt = json.loads((self.root / 'test.prestop.json').read_bytes())
        self.assertEqual(receipt['status'], 'checks_passed')
        self.assertEqual(receipt['scope'], scope)
        self.assertEqual(receipt['identities'], identities)
        self.assertEqual(receipt['capture_sha256'], hashlib.sha256(self.capture_file.read_bytes()).hexdigest())
        state = json.loads(self.state.read_bytes())
        self.state.write_text(json.dumps(dict(state, state='stopped')))
        return 0

    def launch_fixture(self, argv, *, env):
        self.assertEqual(argv, (str(self.launcher), '--recover'))
        self.assertEqual(env[restore.HISTORY_DIGEST_ENV], hashlib.sha256(self.state.read_bytes()).hexdigest())
        self.assertEqual(env['STRATA_PROD_CONFIG'], str(self.config))
        self.assertEqual(env['STRATA_PROD_BIN'], str(self.engine.parents[1]))
        self.assertEqual(env['STRATA_PROD_WORK'], str(self.server.parents[1]))
        restore.validate_clean_environment({key: value for key, value in env.items() if not key.startswith('STRATA_PROD_')})
        self.publish(3, 20, LIB)
        return 20

    def run_round(self, *, omit_approval=False, **overrides):
        args = dict(record_dir=self.root, name='test', host=self.host, guard=self.guard,
                    stop_captured=self.stop_captured, stop=self.stop, quiet=self.quiet, workload=self.workload,
                    launch=self.launch, health_once=self.health, health_probe=self.probe,
                    socket_evidence=self.sockets_read, delay=self.delay, approval=self.approval)
        if omit_approval:
            del args['approval']
        return restore.run_window(**(args | overrides))

    def refused(self, code, **kwargs):
        with self.assertRaises(restore.Refusal) as err:
            self.run_round(**kwargs)
        self.assertEqual(err.exception.code, code)
        return str(err.exception)

    def test_absent_approval_refuses_before_guard(self):
        self.refused_without_stop('APPROVED_TUPLE_REQUIRED', omit_approval=True)
        self.assertFalse(self.capture_file.exists())

    def test_incomplete_approved_tuple_refuses_before_guard(self):
        approval = {role: asset for role, asset in self.approval.items() if role != 'config'}
        self.refused_without_stop('APPROVED_TUPLE_INVALID', approval=approval)
        broken = {**self.approval, 'engine': {'path': str(self.engine), 'sha256': ''}}
        self.refused_without_stop('APPROVED_TUPLE_INVALID', approval=broken)
        self.assertFalse(self.capture_file.exists())

    def test_supplied_retired_production_tuple_refuses_before_guard(self):
        prior = restore.ROOT / 'run/pp-opt-warm-temp0-20261214/window3/part3e_restore_observed_identity_20261217/observed_identity_restore.py'
        prior_text = prior.read_text()
        legacy = {}
        for role in ('launcher', 'config', 'engine'):
            asset = re.search(r"'" + role + r"': \{'path': str\(ROOT / '([^']+)'\),\s*'sha256': '([a-f0-9]{64})'", prior_text)
            self.assertIsNotNone(asset)
            legacy[role] = {'path': str(restore.ROOT / asset[1]), 'sha256': asset[2]}
        self.refused_without_stop('RETIRED_ENGINE_NOT_APPROVABLE', approval=legacy)
        self.assertFalse(self.capture_file.exists())

    def test_mismatched_approval_refuses_before_guard_and_stop(self):
        wrong = {**self.approval, 'engine': {**self.approval['engine'], 'sha256': '0' * 64}}
        self.refused_without_stop('OBSERVED_TUPLE_DIFFERS_FROM_APPROVAL', approval=wrong)
        self.assertTrue(self.capture_file.exists())

    def refused_without_stop(self, code, *, final_fence=False, **kwargs):
        text = self.refused(code, **kwargs)
        self.assertEqual(self.guard_entries, int(final_fence))
        self.assertEqual(self.recovery_entries, int(final_fence))
        self.stop_captured.assert_not_called()
        self.stop.assert_not_called()
        self.quiet.assert_not_called()
        self.launch.assert_not_called()
        self.workload.assert_not_called()
        self.assertFalse(self.restore_file.exists())
        if not code.startswith('PRODUCTION_GENERATION_HISTORY_'):
            self.assertEqual(self.host.state()['state'], 'attached')
        return text

    def test_missing_launch_evidence_refuses_before_stop(self):
        self.launcher.unlink()
        self.assertIn(str(self.launcher), self.refused_without_stop('LAUNCH_EVIDENCE_UNAVAILABLE'))

    def test_missing_launch_callback_refuses_before_stop(self):
        self.assertEqual(self.refused_without_stop('PRESTOP_CALLBACK_INVALID', launch=None),
                         'PRESTOP_CALLBACK_INVALID: launch')

    def test_missing_workload_callback_refuses_before_stop(self):
        self.assertEqual(self.refused_without_stop('PRESTOP_CALLBACK_INVALID', workload=None),
                         'PRESTOP_CALLBACK_INVALID: workload')

    def test_missing_health_probe_refuses_before_stop(self):
        self.assertEqual(self.refused_without_stop('PRESTOP_CALLBACK_INVALID', health_probe=None),
                         'PRESTOP_CALLBACK_INVALID: health_probe')

    def test_wrong_health_probe_signature_refuses_before_stop(self):
        self.assertEqual(self.refused_without_stop('PRESTOP_CALLBACK_INVALID', health_probe=lambda: {}),
                         'PRESTOP_CALLBACK_INVALID: health_probe')

    def test_captured_supervisor_identity_disagrees_before_stop(self):
        def disagree():
            if self.health.call_count == 2:
                self.supervisor.with_name('different-interpreter').touch()
                exe = self.proc / '10/exe'
                exe.unlink()
                exe.symlink_to(self.supervisor.with_name('different-interpreter'))
            return self.health_value
        self.health.side_effect = disagree
        self.assertIn('supervisor', self.refused_without_stop('CAPTURE_PROCESS_DRIFT', final_fence=True))

    def test_socket_absent_at_final_fence_refuses_before_stop(self):
        ok, missing = {'exists': True, 'accepts': True}, {'exists': False, 'accepts': False}
        self.sockets_read.side_effect = [ok, ok, ok, missing]
        self.assertIn(self.sockets[1], self.refused_without_stop('MISSING_RESTORE_SOCKET', final_fence=True))

    def test_prestop_receipt_write_failure_refuses_before_stop(self):
        def block_receipt(_path):
            if self.sockets_read.call_count == 4:
                (self.root / 'test.prestop.json').mkdir()
            return {'exists': True, 'accepts': True}
        self.sockets_read.side_effect = block_receipt
        self.refused_without_stop('PRESTOP_RECEIPT_WRITE_FAILED', final_fence=True)

    def test_capture_older_than_stop_generation(self):
        def race():
            if self.health.call_count == 2:
                self.publish(3, 30, LIB)
            return self.health_value
        self.health.side_effect = race
        text = self.refused_without_stop('CAPTURE_GENERATION_DRIFT', final_fence=True)
        self.assertIn('captured 2; stop/current 3; re-capture', text)

    def test_stop_ack_from_different_generation_never_recovers(self):
        def race(**kwargs):
            self.stop_fixture(**kwargs)
            state = json.loads(self.state.read_bytes())
            self.state.write_text(json.dumps(dict(state, generation=3)))
            return 0
        self.stop_captured.side_effect = race
        self.refused('CAPTURE_GENERATION_DRIFT')
        self.stop.assert_not_called()
        self.launch.assert_not_called()

    def test_record_missing_engine_hash(self):
        receipt = restore.capture(self.capture_file, host=self.host, health_once=self.health, socket_evidence=self.sockets_read)
        record = restore.load_capture(self.capture_file, receipt)
        del record['assets']['engine']['sha256']
        bad = self.root / 'incomplete.json'
        digest = restore._write_private(bad, record)
        with self.assertRaisesRegex(restore.Refusal, '^MISSING_ENGINE_HASH'):
            restore.load_capture(bad, digest)

    def test_wrong_engine_hash_after_restore(self):
        def wrong(argv, env):
            pid = self.launch_fixture(argv, env=env)
            self.engine.write_bytes(b'wrong binary')
            return pid
        self.launch.side_effect = wrong
        self.refused('RESTORED_ENGINE_HASH_MISMATCH')
        self.launch.assert_called_once()

    def test_missing_health(self):
        self.probe.return_value = None
        self.refused('MISSING_HEALTH_200')
        self.launch.assert_called_once()

    def test_missing_socket(self):
        ok, missing = {'exists': True, 'accepts': True}, {'exists': False, 'accepts': False}
        self.sockets_read.side_effect = [ok, ok, ok, ok, ok, missing]
        self.assertIn(self.sockets[1], self.refused('MISSING_RESTORE_SOCKET'))
        self.launch.assert_called_once()

    def test_doubled_vs_single_accepts_and_records_raw_values(self):
        self.run_round()
        cap = json.loads(self.capture_file.read_bytes())
        result = json.loads(self.restore_file.read_bytes())
        self.assertEqual(set(cap['processes']), set(restore.ROLES))
        self.assertEqual(self.capture_file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(cap['processes']['engine']['ld_library_path_raw'], LIB + ':' + LIB)
        self.assertEqual(result['ld_library_path_raw']['engine'], LIB)
        self.assertEqual(result['scope']['generation'], 3)
        self.assertEqual(result['status'], 'verified')
        self.assertEqual([p['i'] for p in result['health_probes']], list(range(5)))
        self.assertEqual(self.delay.call_count, 4)
        self.stop_captured.assert_called_once()
        self.stop.assert_called_once()
        self.launch.assert_called_once()

    def test_policed_key_in_restore_environment(self):
        with (self.proc / '14/environ').open('ab') as f:
            f.write(b'STRATA_SELECT_UNCATALOGUED=\0')
        self.assertIn('STRATA_SELECT_UNCATALOGUED', self.refused_without_stop('POLICED_KEY_IN_RESTORE_ENVIRONMENT'))

    def test_capture_missing_process_snapshot(self):
        receipt = restore.capture(self.capture_file, host=self.host, health_once=self.health, socket_evidence=self.sockets_read)
        record = restore.load_capture(self.capture_file, receipt)
        del record['processes']['helper']
        bad = self.root / 'incomplete.json'
        digest = restore._write_private(bad, record)
        with self.assertRaisesRegex(restore.Refusal, '^MISSING_PROCESS_SNAPSHOT: helper'):
            restore.load_capture(bad, digest)

    def test_capture_tampering(self):
        receipt = restore.capture(self.capture_file, host=self.host, health_once=self.health, socket_evidence=self.sockets_read)
        with self.capture_file.open('ab') as f:
            f.write(b' ')
        with self.assertRaisesRegex(restore.Refusal, '^CAPTURE_RECORD_CHANGED'):
            restore.load_capture(self.capture_file, receipt)

    def test_old_generation_source_refuses_before_stop(self):
        self.supervisor.write_text('original generation-reset source fixture')
        self.refused_without_stop('GENERATION_CONTINUITY_UNAVAILABLE')

    def test_restart_generation_one_is_not_an_advance(self):
        def reset(argv, env):
            self.publish(1, 20, LIB)
            return 20
        self.launch.side_effect = reset
        self.refused('RESTORE_GENERATION_NOT_ADVANCED_OR_NOT_OWNED')
        self.launch.assert_called_once()

    def test_wrong_launcher_on_disk_after_stop(self):
        def drift(recover):
            self.launcher.write_text('changed')
            recover()
        self.workload.side_effect = drift
        self.refused('RESTORE_ASSET_PATH_OR_HASH_CHANGED')
        self.launch.assert_not_called()

    def test_workload_failure_still_attempts_exactly_one_recovery(self):
        self.workload.side_effect = ValueError('fixture arm failure')
        with self.assertRaisesRegex(ValueError, 'fixture arm failure'):
            self.run_round()
        self.assertEqual((self.guard_entries, self.recovery_entries), (1, 1))
        self.stop_captured.assert_called_once()
        self.stop.assert_called_once()
        self.launch.assert_called_once()
        self.assertEqual(json.loads(self.restore_file.read_bytes())['status'], 'verified')

    def test_approved_route_refuses_standalone_restore_command(self):
        with self.assertRaises(restore.Refusal) as err:
            restore.five_leg_workload(route='five_leg_draft', command='restore', output=self.root / 'trial', variant='part3e_lanecell')
        self.assertEqual(err.exception.code, 'FIVE_LEG_STANDALONE_RESTORE_FORBIDDEN')
        self.stop_captured.assert_not_called()
        self.stop.assert_not_called()
        self.quiet.assert_not_called()
        self.launch.assert_not_called()

    def test_approved_five_leg_route_has_no_standalone_restore_and_uses_checked_recovery(self):
        postimage = project_patch(*DRAFT_PATCH)
        isolated = trial_inputs()
        trial_boot = Mock()
        asset = {'sha256': hashlib.sha256(postimage).hexdigest()}
        load = restore._load_five_leg_runner
        output = self.root / 'trial'

        def checked_load(code, recover):
            with patch('subprocess.Popen', side_effect=AssertionError('external process during fixture load')), \
                 patch('socket.socket', side_effect=AssertionError('socket during fixture load')), \
                 patch('os.kill', side_effect=AssertionError('signal during fixture load')):
                runner = load(code, recover)
            self.assertFalse(hasattr(runner, 'main'))
            self.assertFalse(hasattr(runner, 'PROD_ENGINE_SHA'))
            self.assertFalse(hasattr(runner, 'restore_port_free'))
            self.assertFalse(hasattr(runner, 'LAUNCHER'))
            for entry in (runner.restore, runner.restore_after_drain):
                with self.assertRaises(restore.Refusal) as err:
                    entry()
                self.assertEqual(err.exception.code, 'FIVE_LEG_STANDALONE_RESTORE_FORBIDDEN')
            self.stop.assert_not_called()
            self.launch.assert_not_called()
            runner.prepare = Mock(side_effect=lambda _args: output.mkdir())
            def fixture_trial(variant, lost_reruns, drafting):
                config = output / 'window-config.json'
                config.write_text('{}')
                with self.assertRaises(restore.Refusal) as err:
                    runner.TRIAL_BOOT(config=config, env={}, log_path=output / 'log')
                self.assertEqual(err.exception.code, 'TRIAL_CONFIG_SOCKET_PAIR_MISMATCH')
                trial_boot.assert_not_called()
                self.assertEqual(runner.TRIAL_SOCKET_PAIR, isolated['trial_socket_pair'])
                config.write_text(json.dumps(dict(zip(('expert_helper_socket', 'expert_helper_socket2'),
                                                       runner.TRIAL_SOCKET_PAIR))))
                runner.TRIAL_BOOT(config=config, env={}, log_path=output / 'log')
                trial_boot.assert_called_once_with(config=config, env={}, log_path=output / 'log', **isolated)
                return {'variant': variant, 'status': 'pass'}
            runner.run_variant = fixture_trial
            return runner

        with patch.object(restore, '_read_file', return_value=(asset, postimage)) as read_source:
            workload = restore.five_leg_workload(route='five_leg_draft', command='run', output=output, variant='part3e_lanecell',
                                                 trial_boot=trial_boot, **isolated)
        read_source.assert_called_once_with(restore.FIVE_LEG_SOURCE, contents=True)
        with patch.object(restore, '_load_five_leg_runner', side_effect=checked_load):
            self.run_round(workload=workload)
        self.assertTrue(json.loads((output / 'ladder_verdict.json').read_bytes())['restore_ok'])
        self.assertEqual((self.guard_entries, self.recovery_entries), (1, 1))
        self.stop_captured.assert_called_once()
        self.stop.assert_called_once()
        self.launch.assert_called_once()

    def test_shell_contamination_is_not_forwarded(self):
        key = 'STRATA_ATTN_V3'
        old = os.environ.get(key)
        self.addCleanup(os.environ.pop if old is None else os.environ.__setitem__, *([key, None] if old is None else [key, old]))
        os.environ[key] = '1'
        self.run_round()
        self.assertNotIn(key, self.launch.call_args.kwargs['env'])


    def test_missing_history_before_stop_never_enters_guard(self):
        self.state.unlink()
        self.refused_without_stop('PRODUCTION_GENERATION_HISTORY_MISSING')

    def test_changed_history_during_drain_refuses_before_launch(self):
        def rewrite():
            self.state.write_bytes(self.state.read_bytes() + b' ')
            return 0
        self.stop.side_effect = rewrite
        self.refused('PRODUCTION_GENERATION_HISTORY_MISMATCH')
        self.stop_captured.assert_called_once()
        self.stop.assert_called_once()
        self.launch.assert_not_called()

    def test_missing_history_after_trial_refuses_before_drain_or_launch(self):
        def remove_history(recover):
            self.state.unlink()
            recover()
        self.workload.side_effect = remove_history
        self.refused('PRODUCTION_GENERATION_HISTORY_MISSING')
        self.stop_captured.assert_called_once()
        self.stop.assert_not_called()
        self.launch.assert_not_called()


SUPERVISOR_PATCH = ('supervisor_generation_continuity.patch', 'tools/mixed_gpu/pair_supervisor.py',
                    '1ff44134e73f4006f962bad25ed344b921ec18326f84321b09741ec4db7ed7a6', restore.CONTINUITY_SHA256)
DRAFT_PATCH = ('five_leg_boot_library_path_normalization.patch', str(restore.FIVE_LEG_SOURCE.relative_to(restore.ROOT)),
               'd73bf6a528250cfcdc07fd34dc48d8b55e731d2c1b05288f5899f3628128e6d1', restore.FIVE_LEG_SOURCE_SHA256)


def project_patch(patch_name, target, before_sha, after_sha):
    before = (restore.ROOT / target).read_bytes()
    assert hashlib.sha256(before).hexdigest() == before_sha
    lines = before.splitlines(keepends=True)
    header, old_path, new_path, *diff = (HERE / patch_name).read_bytes().splitlines(keepends=True)
    assert header == f'diff --git a/{target} b/{target}\n'.encode()
    assert old_path == f'--- a/{target}\n'.encode() and new_path == f'+++ b/{target}\n'.encode()
    i, hunks = 0, []
    while i < len(diff):
        match = re.fullmatch(rb'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*\n', diff[i])
        assert match
        old_start, old_count, new_start, new_count = (int(group or 1) for group in match.groups())
        old, new = [], []
        i += 1
        while i < len(diff) and not diff[i].startswith(b'@@ '):
            line = diff[i]
            assert line[:1] in (b' ', b'+', b'-')
            if line[:1] != b'+':
                old.append(line[1:])
            if line[:1] != b'-':
                new.append(line[1:])
            i += 1
        assert (len(old), len(new)) == (old_count, new_count)
        hunks.append((old_start - 1, new_start - 1, old, new))
    for _, n, old, new in hunks:
        assert lines[n:n + len(old)] == old
        lines[n:n + len(old)] = new
    post = b''.join(lines)
    assert hashlib.sha256(post).hexdigest() == after_sha
    for _, n, old, new in reversed(hunks):
        assert lines[n:n + len(new)] == new
        lines[n:n + len(new)] = old
    assert b''.join(lines) == before
    return post


def trial_inputs():
    base = restore.ROOT / 'run'
    return dict(trial_state_path=str(base / 'trial-spill40-supervisor.json'),
                trial_lock=str(base / 'trial-spill40-supervisor.lock'),
                trial_socket_pair=(str(base / 'trial-spill40.sock'), str(base / 'trial-spill40-2.sock')))


class PatchValidity(unittest.TestCase):
    def test_strict_git_apply_checks(self):
        for patch_name, *_ in (SUPERVISOR_PATCH, DRAFT_PATCH):
            with self.subTest(patch=patch_name):
                check = subprocess.run(['git', 'apply', '--check', '--whitespace=error-all', str(HERE / patch_name)],
                                       cwd=restore.ROOT, capture_output=True, text=True)
                print(f'{patch_name}: Git check exit {check.returncode}', flush=True)
                self.assertEqual((check.returncode, check.stderr), (0, ''))

    def test_hunks_round_trip_to_original_bytes(self):
        for spec in (SUPERVISOR_PATCH, DRAFT_PATCH):
            with self.subTest(patch=spec[0]):
                project_patch(*spec)


class ProductionHistory(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix='history-fixture-', dir=HERE)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.supervisor = types.ModuleType('supervisor_fixture')
        self.supervisor.__file__ = str(restore.ROOT / SUPERVISOR_PATCH[1])
        exec(compile(project_patch(*SUPERVISOR_PATCH), SUPERVISOR_PATCH[1], 'exec'), vars(self.supervisor))
        self.supervisor.PRODUCTION_STATE = self.root / 'prod-swift15-f16kv-mixed-supervisor.json'
        self.supervisor.PRODUCTION_LOCK = self.root / 'mixed-supervisor.lock'
        self.supervisor.PRODUCTION_SOCKETS = tuple(self.root / name for name in
                                                   ('prod-iq3xxs-ud-mixed.sock', 'prod-iq3xxs-ud-mixed2.sock'))
        self.args = argparse.Namespace(state=self.supervisor.PRODUCTION_STATE, lock=self.supervisor.PRODUCTION_LOCK,
                                       socket=list(self.supervisor.PRODUCTION_SOCKETS), config=None,
                                       nice=0, launcher=self.root / 'not-a-launcher', stop_timeout=1)

    def stopped_history(self):
        self.args.lock.touch()
        self.args.state.write_text('{"generation":2,"state":"stopped","supervisor_pid":10,"launcher_pid":11}')
        return {restore.HISTORY_DIGEST_ENV: hashlib.sha256(self.args.state.read_bytes()).hexdigest()}

    def test_ordinary_production_run_requires_digest(self):
        self.stopped_history()
        argv = ['pair_supervisor.py', 'run', '--launcher', str(self.args.launcher),
                '--state', str(self.args.state), '--lock', str(self.args.lock)]
        for path in self.args.socket:
            argv.extend(('--socket', str(path)))
        for supplied in ({}, {restore.HISTORY_DIGEST_ENV: ''}):
            with self.subTest(environment=supplied), patch('sys.argv', argv), patch.dict(os.environ, supplied, clear=True), \
                 patch('signal.signal'), patch('subprocess.Popen') as launch, patch.object(self.supervisor, 'write_json') as publish:
                with self.assertRaisesRegex(RuntimeError, '^PRODUCTION_GENERATION_HISTORY_DIGEST_REQUIRED$'):
                    self.supervisor.main()
                launch.assert_not_called()
                publish.assert_not_called()

    def test_matching_history_releases_gated_child_under_lock(self):
        environment = self.stopped_history()
        read_fds = []
        child = Mock()
        child.pid = 1234

        def assert_locked():
            with self.args.lock.open('r+') as contender:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def fake_spawn(argv, *, env, pass_fds, start_new_session):
            self.assertTrue(start_new_session)
            self.assertEqual(argv[4], self.supervisor.GATED_EXEC)
            assert_locked()
            read_fds.append(os.dup(pass_fds[0]))
            self.addCleanup(os.close, read_fds[-1])
            os.set_blocking(read_fds[-1], False)
            with self.assertRaises(BlockingIOError):
                os.read(read_fds[-1], 1)
            return child

        real_write = os.write

        def permit(fd, data):
            assert_locked()
            self.assertEqual(data, b'1')
            return real_write(fd, data)

        class PublicationBoundary(Exception):
            pass

        with patch.dict(os.environ, environment, clear=True), patch('signal.signal'), \
             patch.object(self.supervisor, 'enable_subreaper'), patch('subprocess.Popen', side_effect=fake_spawn) as launch, \
             patch('os.write', side_effect=permit), patch.object(self.supervisor, 'process_token', return_value=None), \
             patch.object(self.supervisor, 'stop_group'), patch.object(self.supervisor, 'capture_sockets'), \
             patch.object(self.supervisor, 'release_sockets'), \
             patch.object(self.supervisor, 'write_json', side_effect=PublicationBoundary) as publish:
            with self.assertRaises(PublicationBoundary):
                self.supervisor.supervise(self.args)
        launch.assert_called_once()
        publish.assert_called_once()
        self.assertEqual(publish.call_args.args[1]['generation'], 3)
        self.assertEqual(os.read(read_fds[0], 2), b'1')

    def replace_path(self, path):
        replacement = path.with_suffix('.replacement')
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)

    def assert_replacement_refused(self, path, reason, during_spawn):
        environment = self.stopped_history()
        read_fds = []
        child = Mock()

        def fake_spawn(argv, *, env, pass_fds, start_new_session):
            self.assertTrue(start_new_session)
            self.assertEqual(argv[4], self.supervisor.GATED_EXEC)
            self.assertNotIn(restore.HISTORY_DIGEST_ENV, env)
            with self.args.lock.open('r+') as contender:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            read_fds.append(os.dup(pass_fds[0]))
            self.addCleanup(os.close, read_fds[-1])
            self.replace_path(path)
            return child

        before_spawn = None if during_spawn else lambda: self.replace_path(path)
        with patch.dict(os.environ, environment, clear=True), patch('signal.signal'), \
             patch.object(self.supervisor, 'enable_subreaper', side_effect=before_spawn), \
             patch('subprocess.Popen', side_effect=fake_spawn) as launch, patch.object(self.supervisor, 'write_json') as publish:
            with self.assertRaisesRegex(RuntimeError, '^' + reason + '$'):
                self.supervisor.supervise(self.args)
            self.assertEqual(launch.call_count, int(during_spawn))
            publish.assert_not_called()
        if during_spawn:
            os.set_blocking(read_fds[0], False)
            self.assertEqual(os.read(read_fds[0], 1), b'')
            child.wait.assert_called_once_with(timeout=5)
        else:
            child.wait.assert_not_called()

    def test_history_replacement_before_and_during_spawn_never_releases_launcher(self):
        for during_spawn in (False, True):
            with self.subTest(during_spawn=during_spawn):
                self.assert_replacement_refused(self.args.state, 'PRODUCTION_GENERATION_HISTORY_MISMATCH', during_spawn)

    def test_lock_path_replacement_before_and_during_spawn_never_releases_launcher(self):
        for during_spawn in (False, True):
            with self.subTest(during_spawn=during_spawn):
                self.assert_replacement_refused(self.args.lock, 'PRODUCTION_LOCK_IDENTITY_CHANGED', during_spawn)

    def test_history_content_changed_in_place_during_spawn_never_releases_launcher(self):
        original = self.replace_path
        try:
            self.replace_path = lambda path: path.write_bytes(path.read_bytes() + b' ')
            self.assert_replacement_refused(self.args.state, 'PRODUCTION_GENERATION_HISTORY_MISMATCH', True)
        finally:
            self.replace_path = original

    def test_provisioning_refuses_valid_history_even_without_a_lock(self):
        self.stopped_history()
        self.args.lock.unlink()
        raw = self.args.state.read_bytes()
        metadata = self.args.state.stat()
        with patch('subprocess.Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, '^PRODUCTION_HISTORY_PROVISIONING_NOT_FRESH$'):
                self.supervisor.provision_production_history()
        self.assertEqual(self.args.state.read_bytes(), raw)
        self.assertEqual(self.args.state.stat().st_ino, metadata.st_ino)
        self.assertFalse(self.args.lock.exists())
        launch.assert_not_called()

    def refused(self, name, environment=None):
        self.args.lock.touch()
        with patch.dict(os.environ, environment or {}, clear=True), patch.object(self.supervisor, 'enable_subreaper') as setup, \
             patch('signal.signal'), patch('subprocess.Popen') as launch, patch.object(self.supervisor, 'write_json') as publish:
            with self.assertRaisesRegex(RuntimeError, '^' + name + '$'):
                self.supervisor.supervise(self.args)
        setup.assert_not_called()
        launch.assert_not_called()
        publish.assert_not_called()

    def test_production_generation_history_missing(self):
        self.refused('PRODUCTION_GENERATION_HISTORY_MISSING')
        self.assertFalse(self.args.state.exists())

    def test_production_generation_history_unreadable(self):
        self.args.state.mkdir()
        self.refused('PRODUCTION_GENERATION_HISTORY_UNREADABLE')

    def test_production_generation_history_invalid(self):
        for invalid in (b'{', b'{"generation": true}', b'{"generation": 2, "state": "stopped"}'):
            with self.subTest(invalid=invalid):
                self.args.state.write_bytes(invalid)
                self.refused('PRODUCTION_GENERATION_HISTORY_INVALID')

    def test_production_generation_history_wrong_lock(self):
        self.args.lock = self.root / 'wrong.lock'
        self.refused('PRODUCTION_COORDINATES_INVALID')

    def test_recovery_history_mismatch_under_canonical_lock(self):
        self.args.state.write_text('{"generation":2,"state":"stopped","supervisor_pid":10,"launcher_pid":11}')
        self.refused('PRODUCTION_GENERATION_HISTORY_MISMATCH', {restore.HISTORY_DIGEST_ENV: '0' * 64})

    def test_first_provisioning_seeds_history_without_launch(self):
        with patch('subprocess.Popen') as launch:
            self.assertEqual(self.supervisor.provision_production_history(), 0)
            launch.assert_not_called()
        with self.supervisor.open_production_history(self.args.state) as state:
            history, identity = self.supervisor.read_production_history(self.args.state, state)
        self.assertEqual(history['generation'], 0)
        self.assertEqual(identity[1], hashlib.sha256(self.args.state.read_bytes()).hexdigest())
        self.assertTrue(self.args.lock.is_file())
        with self.assertRaisesRegex(RuntimeError, '^PRODUCTION_HISTORY_PROVISIONING_NOT_FRESH$'):
            self.supervisor.provision_production_history()


class DraftBoundary(unittest.TestCase):
    def test_controls_manifest_route_cannot_reach_five_leg_loader(self):
        manifest = HERE.parents[1] / 'controls_block_manifest_20261217/controls_manifest.json'
        route = json.loads(manifest.read_bytes())['block']
        self.assertEqual(route, 'controls_only')
        with patch.object(restore, '_trial_isolation') as isolate, \
             patch.object(restore, '_restricted_five_leg_code') as load:
            with self.assertRaisesRegex(restore.Refusal, '^FIVE_LEG_CONTROLS_ROUTE_FORBIDDEN$'):
                restore.five_leg_workload(route=route, command='run', output=HERE / 'unused-controls-output',
                                          variant='part3e_lanecell', **trial_inputs())
            with self.assertRaisesRegex(restore.Refusal, '^FIVE_LEG_ROUTE_NOT_APPROVED$'):
                restore.five_leg_workload(command='run', output=HERE / 'unused-controls-output',
                                          variant='part3e_lanecell', **trial_inputs())
        isolate.assert_not_called()
        load.assert_not_called()

    def test_direct_draft_restore_refuses_by_name(self):
        source = project_patch(*DRAFT_PATCH)
        stderr = io.StringIO()
        with patch('sys.argv', [str(restore.FIVE_LEG_SOURCE), 'restore']), contextlib.redirect_stderr(stderr), \
             patch('subprocess.Popen') as launch, patch('socket.socket') as socket, patch('os.kill') as signal:
            with self.assertRaises(SystemExit) as err:
                exec(compile(source, str(restore.FIVE_LEG_SOURCE), 'exec'),
                     {'__name__': '__main__', '__file__': str(restore.FIVE_LEG_SOURCE)})
        self.assertEqual(err.exception.code, 2)
        self.assertIn('FIVE_LEG_STANDALONE_RESTORE_FORBIDDEN', stderr.getvalue())
        launch.assert_not_called()
        socket.assert_not_called()
        signal.assert_not_called()

    def test_trial_isolation_requires_each_field(self):
        for field in trial_inputs():
            with self.subTest(field=field), self.assertRaisesRegex(restore.Refusal, '^TRIAL_ISOLATION_REQUIRED$'):
                restore.five_leg_workload(route='five_leg_draft', command='run', output=HERE / 'unused-trial-output',
                                          variant='part3e_lanecell', **(trial_inputs() | {field: None}))

    def test_trial_isolation_refuses_production_coordinates_and_duplicate_sockets(self):
        bad = dict(trial_state_path=(str(restore.STATE),), trial_lock=(str(restore.LOCK),),
                   trial_socket_pair=(restore.PRODUCTION_SOCKETS, (trial_inputs()['trial_socket_pair'][0],) * 2))
        for field, values in bad.items():
            for value in values:
                with self.subTest(field=field), self.assertRaisesRegex(restore.Refusal, '^TRIAL_ISOLATION_INVALID:'):
                    restore.five_leg_workload(route='five_leg_draft', command='run', output=HERE / 'unused-trial-output',
                                              variant='part3e_lanecell', **(trial_inputs() | {field: value}))


if __name__ == '__main__':
    unittest.main(verbosity=2)
