import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import Mock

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
        self.launcher = self.root / 'launcher.sh'
        self.supervisor = self.root / 'pair_supervisor.py'
        self.config = self.root / 'prod.json'
        self.engine = self.root / 'pin/rpcw-hip/strata'
        self.server = self.root / 'work/serve/server.py'
        self.sockets = [str(self.root / f'sock{i}') for i in range(2)]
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
        self.expected = {role: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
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

    def publish(self, generation, pid, lib):
        paths = (self.supervisor, self.launcher, self.root / 'helper', self.server, self.engine)
        cmds = [
            ['/usr/bin/python3', str(self.supervisor), 'run', '--launcher', str(self.launcher), '--config',
             str(self.config), '--state', str(self.state), '--socket', self.sockets[0], '--socket', self.sockets[1]],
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
        self.assertEqual(env['STRATA_PROD_CONFIG'], str(self.config))
        self.assertEqual(env['STRATA_PROD_BIN'], str(self.engine.parents[1]))
        self.assertEqual(env['STRATA_PROD_WORK'], str(self.server.parents[1]))
        restore.validate_clean_environment({key: value for key, value in env.items() if not key.startswith('STRATA_PROD_')})
        self.publish(3, 20, LIB)
        return 20

    def run_round(self, **overrides):
        args = dict(record_dir=self.root, name='test', host=self.host, guard=guard,
                    stop_captured=self.stop_captured, stop=self.stop, quiet=self.quiet, workload=self.workload,
                    launch=self.launch, health_once=self.health, health_probe=self.probe,
                    socket_evidence=self.sockets_read, delay=self.delay, expected=self.expected)
        return restore.run_window(**(args | overrides))

    def refused(self, code, **kwargs):
        with self.assertRaises(restore.Refusal) as err:
            self.run_round(**kwargs)
        self.assertEqual(err.exception.code, code)
        return str(err.exception)

    def test_observed_tuple_differs_from_compiled_pin(self):
        text = self.refused('OBSERVED_TUPLE_DIFFERS_FROM_EXPECTATION', expected=restore.LEGACY)
        for expected in (str(self.launcher), self.expected['engine']['sha256'], restore.LEGACY['engine']['sha256']):
            self.assertIn(expected, text)
        self.stop_captured.assert_not_called()
        self.stop.assert_not_called()
        self.launch.assert_not_called()
        self.assertTrue(self.capture_file.exists())

    def refused_without_stop(self, code, **kwargs):
        text = self.refused(code, **kwargs)
        self.stop_captured.assert_not_called()
        self.stop.assert_not_called()
        self.launch.assert_not_called()
        self.workload.assert_not_called()
        self.assertFalse(self.restore_file.exists())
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
        self.assertIn('supervisor', self.refused_without_stop('CAPTURE_PROCESS_DRIFT'))

    def test_socket_absent_at_final_fence_refuses_before_stop(self):
        ok, missing = {'exists': True, 'accepts': True}, {'exists': False, 'accepts': False}
        self.sockets_read.side_effect = [ok, ok, ok, missing]
        self.assertIn(self.sockets[1], self.refused_without_stop('MISSING_RESTORE_SOCKET'))

    def test_prestop_receipt_write_failure_refuses_before_stop(self):
        def block_receipt(_path):
            if self.sockets_read.call_count == 4:
                (self.root / 'test.prestop.json').mkdir()
            return {'exists': True, 'accepts': True}
        self.sockets_read.side_effect = block_receipt
        self.refused_without_stop('PRESTOP_RECEIPT_WRITE_FAILED')

    def test_capture_older_than_stop_generation(self):
        def race():
            if self.health.call_count == 2:
                self.publish(3, 30, LIB)
            return self.health_value
        self.health.side_effect = race
        text = self.refused_without_stop('CAPTURE_GENERATION_DRIFT')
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
        self.assertIn('STRATA_SELECT_UNCATALOGUED', self.refused('POLICED_KEY_IN_RESTORE_ENVIRONMENT'))
        self.stop_captured.assert_not_called()
        self.launch.assert_not_called()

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
        self.refused('GENERATION_CONTINUITY_UNAVAILABLE')
        self.stop_captured.assert_not_called()
        self.launch.assert_not_called()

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
        self.launch.assert_called_once()
        self.assertEqual(json.loads(self.restore_file.read_bytes())['status'], 'verified')

    def test_five_leg_workload_recovery_binding(self):
        runner = types.SimpleNamespace(restore=Mock(), restore_after_drain=Mock(), restore_with_summary=Mock())
        original = runner.restore, runner.restore_after_drain, runner.restore_with_summary
        legs = []
        summary = {}
        def invoke():
            for leg in ('warmup', 'warm_repeat_1', 'warm_repeat_2', 'warm_repeat_3', 'warm_repeat_4'):
                legs.append(leg)
            runner.restore_with_summary(summary)
        self.run_round(workload=restore.five_leg_workload(runner, invoke))
        self.assertEqual(len(legs), 5)
        self.assertTrue(summary['restore_ok'])
        self.assertEqual((runner.restore, runner.restore_after_drain, runner.restore_with_summary), original)
        for callback in original:
            callback.assert_not_called()
        self.launch.assert_called_once()

    def test_shell_contamination_is_not_forwarded(self):
        key = 'STRATA_ATTN_V3'
        old = os.environ.get(key)
        self.addCleanup(os.environ.pop if old is None else os.environ.__setitem__, *([key, None] if old is None else [key, old]))
        os.environ[key] = '1'
        self.run_round()
        self.assertNotIn(key, self.launch.call_args.kwargs['env'])


class DeliveredPatchValidity(unittest.TestCase):
    def test_delivered_patches_pass_git_apply_check(self):
        for name in ('supervisor_generation_continuity.patch', 'five_leg_boot_library_path_normalization.patch'):
            with self.subTest(patch=name):
                cmd = ['git', 'apply', '--check', '--whitespace=error-all', str(HERE / name)]
                check = subprocess.run(cmd, cwd=restore.ROOT, capture_output=True, text=True)
                print(f'{name}: git apply --check --whitespace=error-all exit {check.returncode}', flush=True)
                self.assertEqual(check.returncode, 0, check.stdout + check.stderr)

    def test_delivered_hunks_round_trip_to_exact_target_bytes(self):
        cases = (
            ('supervisor_generation_continuity.patch', 'tools/mixed_gpu/pair_supervisor.py', 319, 7, 18,
             '1ff44134e73f4006f962bad25ed344b921ec18326f84321b09741ec4db7ed7a6', restore.CONTINUITY_SHA256),
            ('five_leg_boot_library_path_normalization.patch',
             'run/pp-opt-warm-temp0-20261214/window3/part3e_registry_draft_20261217/draft_runner.py', 2173, 7, 8,
             'd73bf6a528250cfcdc07fd34dc48d8b55e731d2c1b05288f5899f3628128e6d1', None),
        )
        for patch, relpath, first, old_count, new_count, before_sha, after_sha in cases:
            with self.subTest(patch=patch):
                before = (restore.ROOT / relpath).read_bytes()
                header, old_path, new_path, hunk, *body = (HERE / patch).read_bytes().splitlines(keepends=True)
                self.assertEqual(header, f'diff --git a/{relpath} b/{relpath}\n'.encode())
                self.assertEqual(old_path, f'--- a/{relpath}\n'.encode())
                self.assertEqual(new_path, f'+++ b/{relpath}\n'.encode())
                self.assertEqual(hunk, f'@@ -{first},{old_count} +{first},{new_count} @@\n'.encode())
                self.assertTrue(all(line[:1] in (b' ', b'+', b'-') for line in body))
                old = [line[1:] for line in body if not line.startswith(b'+')]
                new = [line[1:] for line in body if not line.startswith(b'-')]
                self.assertEqual((len(old), len(new)), (old_count, new_count))
                lines = before.splitlines(keepends=True)
                i = first - 1
                self.assertEqual(lines[i:i + old_count], old)
                projected = lines[:i] + new + lines[i + old_count:]
                self.assertEqual(projected[i:i + new_count], new)
                reverted = b''.join(projected[:i] + old + projected[i + new_count:])
                self.assertEqual(reverted, before)
                digest = hashlib.sha256(b''.join(projected)).hexdigest()
                self.assertEqual(hashlib.sha256(reverted).hexdigest(), before_sha)
                if after_sha is not None:
                    self.assertEqual(digest, after_sha)
                print(f'{patch}: before={before_sha} projected={digest} reverted={before_sha}', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)