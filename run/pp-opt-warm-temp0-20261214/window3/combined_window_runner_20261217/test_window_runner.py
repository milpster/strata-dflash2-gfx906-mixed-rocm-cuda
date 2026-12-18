"""Offline tests: every launch, stop, /proc read and HTTP operation is faked."""
from contextlib import redirect_stdout
import io
import errno
import hashlib
import hmac
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import window_runner as w
import prompt_identity as prompt
import leg_only as leg


SAMPLE = [
    '--host', 'approved-prod-host', '--expected-live-config', 'prod-config-fastest-on-record-6e2b48f4-9d16742d.json',
    '--out', 'run/combined-window-20261217-execution',
]
for name in ('01_attention_all_off_control', '02_selector_mode_zero_control', '04_simt_mode_1', '05_simt_mode_2'):
    SAMPLE.extend(('--arm', str(w.ARM_RECORDS / f'{name}.config.json'), w.ARM_ENGINE_SHA))


class WindowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=w.RUN, prefix='.mock-')
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.args = w.parse(SAMPLE)
        self.args.out = self.tmp / 'results'
        self.arm = w.Arm(self.tmp / 'control.json', self.tmp / 'control.record.json', 'a'*64,
                         Path('/fixture/strata'), 'b'*64, {}, ['/fixture/strata', '--serve'],
                         self.tmp / 'engine.log', {'helper_sha256': 'c'*64}, b'{}', 'd'*64)
        self.before = {'state': {'generation': 7}, 'live': (71, '80', []), 'history': b'gen 7\n'}
        for n, peer in enumerate(('engine','server','helper'), 72):
            self.before['state'].update({peer+'_pid': n, peer+'_start': 81})
        self.before['rows'] = [(w.STATE, self.before['state'], self.before['live'])]
        self.host = Mock(spec=w.Host)
        self.host.out = self.args.out
        self.test_key = bytes(range(32)).hex()
        self.host.approval_key = self.test_key
        anchor = patch.object(w, 'operator_key_commitment', return_value=hashlib.sha256(bytes.fromhex(self.test_key)).hexdigest())
        anchor.start()
        self.addCleanup(anchor.stop)
        self.host.cancelled = False
        self.host.stop_used = False
        self.host.cleanup_hold = None
        self.host.cleanup_complete = False
        self.host.restore_plan = {'authorization': self.approval(), 'authorization_sha256': 'a'*64}
        self.host.accept_cleanup_receipt.side_effect = lambda before: w.Host.accept_cleanup_receipt(self.host, before)
        self.host.apply_restore_disposition.side_effect = lambda before: self.host.accept_cleanup_receipt(before)
        self.phase = 'live'
        self.host.preflight.return_value = [self.arm]
        self.host.trial_lane_absence.return_value = {}
        self.host.prepare_restore.return_value = {}
        self.files = patch.object(w, 'process_file_identities', return_value={}).start()
        self.addCleanup(patch.stopall)
        self.logs = patch.object(w, 'verify_log_slices').start()
        self.host.port_free.side_effect = lambda: self.phase == 'quiet'
        self.host.stack_clear.side_effect = lambda: self.phase == 'quiet'
        self.host.production_drain.side_effect = self.mock_drain
        self.host.live_production.side_effect = self.mock_live
        self.host.stop_once.side_effect = self.mock_stop
        self.host.preboot_quiet.side_effect = lambda before: w.Host.preboot_quiet(self.host, before)
        self.host.launch.side_effect = self.mock_launch
        self.host.teardown.side_effect = lambda *_: setattr(self, 'phase', 'quiet')
        self.host.restore.side_effect = lambda *_: setattr(self, 'phase', 'restored')
        self.host.identity.side_effect = self.fake_identity

    def approval(self):
        return {'host': self.args.host, 'window': str(self.args.out), 'window_id': 'a'*32,
                'owner_uid': os.geteuid(), 'expires_unix': int(w.time.time()) + 600,
                'approval_reference': w.RESTORE_APPROVAL_REFERENCE,
                'exclusive_socket_control': 'no_other_same_uid_or_privileged_socket_writers',
                'production': w.production_generation(self.before['state'], self.before['live']),
                'paths': {str(path): 'unlink_if_pinned_socket_is_drained' for path in w.SOCKETS[:2]}}

    def mock_live(self, _):
        self.assertEqual(self.phase, 'live')
        return self.before

    def mock_stop(self, _):
        self.assertEqual(self.phase, 'live')
        self.host.stop_used = True
        self.phase = 'quiet'

    def mock_drain(self, _):
        self.assertNotEqual(self.phase, 'live')
        return {str(p): {'node': 'file', 'residual': True, 'drained': True}
                for p in (*w.SOCKETS, w.STATE, w.PROD_LOCK)}, [{'gone': True, 'pid': 71, 'start_ticks': '80'}]

    def mock_launch(self, *_):
        self.assertEqual(self.phase, 'quiet')
        self.assertTrue((self.args.out / 'preboot-quiet.json').exists())
        self.phase = 'arm'
        return Mock(pid=300)

    def fake_identity(self, arm, output, process, state):
        value = {'state': {'generation': 1}, 'boot_logs': {'engine': 'fixture'},
                 'config_sha256': arm.sha if arm else 'a'*64, 'engine_sha256': arm.engine_sha if arm else 'b'*64,
                 'peers': {'server': {'pid': 300}}, 'supervisor': {}, 'scripts': {}, 'process_files': {},
                 'peer_argv': dict.fromkeys(('engine','server','helper'), ['fake']), 'listener': {'pid': 300}}
        w.write_json(output / ('arm-identity.json' if arm else 'restore-identity.json'), value)
        return value

    def test_missing_config_refuses_before_stop(self):
        self.host.preflight.side_effect = lambda _: [w.load_arm(self.arm.path, self.arm.engine_sha)]
        with self.assertRaisesRegex(RuntimeError, 'missing arm config'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.host.restore.assert_not_called()
        self.assertFalse(self.args.out.exists())

    def test_live_production_precondition_refuses_wrong_owner(self):
        self.args.expected_live_config = self.tmp / 'approved.json'
        self.args.expected_live_config.touch()
        self.host.health.return_value = True
        self.host.supervisor_rows.return_value = [(w.STATE, {}, (71, '80', ['--config', '/wrong.json']))]
        self.host.live_production.side_effect = lambda a: w.Host.live_production(self.host, a)
        with self.assertRaisesRegex(RuntimeError, 'healthy production config does not match'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.host.launch.assert_not_called()

    def test_live_production_precondition_refuses_bad_health(self):
        self.host.health.return_value = False
        self.host.live_production.side_effect = lambda a: w.Host.live_production(self.host, a)
        with self.assertRaisesRegex(RuntimeError, 'health is not HTTP 200'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_a_second_stop_is_impossible(self):
        self.host.stop_used = False
        self.host.environment = {}
        with patch.object(w, 'owner', return_value=(self.before['state'], self.before['live'])), \
             patch.object(w, 'consume_restore_approval'), patch.object(w.subprocess, 'run') as run:
            w.Host.stop_once(self.host, self.before)
            with self.assertRaisesRegex(RuntimeError, 'second production stop'):
                w.Host.stop_once(self.host, self.before)
        run.assert_called_once_with([str(w.STOP)], check=True, cwd=w.ROOT, timeout=120, env={})
        self.host.end_supervisor.assert_not_called()
        self.host.quiet.assert_not_called()

    def test_teardown_missing_state_refuses_without_signaling(self):
        process = Mock(pid=42)
        with patch.object(w, 'TRIAL_STATE', self.tmp / 'missing-supervisor.json'):
            with self.assertRaisesRegex(RuntimeError, 'missing or unsafe supervisor state'):
                w.Host.teardown(self.host, process, None)
        self.host.end_supervisor.assert_not_called()
        self.host.quiet.assert_not_called()

    def test_leg_failure_restores_before_exit_and_does_not_retry(self):
        self.host.grade.side_effect = RuntimeError('mock leg failed')
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        methods = [c[0] for c in self.host.method_calls if c[0] in ('live_production','stop_once','preboot_quiet','launch','grade','teardown','restore')]
        self.assertEqual(methods, ['live_production','stop_once','preboot_quiet','launch','grade','teardown','restore'])
        self.assertTrue((self.args.out / 'window-result.json').is_file())

    def test_continue_only_after_arm_teardown(self):
        self.args.continue_on_arm_failure = True
        other = replace(self.arm, path=self.tmp / 'other.json', log=self.tmp / 'other.log')
        self.host.preflight.return_value = [self.arm, other]
        self.host.grade.side_effect = [RuntimeError('mock leg failed'), None]
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        steps = [c[0] for c in self.host.method_calls]
        self.assertEqual([s for s in steps if s in ('stop_once', 'launch', 'grade', 'teardown', 'restore')],
                         ['stop_once', 'launch', 'grade', 'teardown', 'launch', 'grade', 'teardown', 'restore'])

    def test_teardown_failure_cannot_continue_even_with_flag(self):
        self.args.continue_on_arm_failure = True
        other = replace(self.arm, path=self.tmp / 'other.json', log=self.tmp / 'other.log')
        self.host.preflight.return_value = [self.arm, other]
        self.host.teardown.side_effect = RuntimeError('no state')
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        self.host.launch.assert_called_once()
        self.host.restore.assert_called_once()

    def test_unproven_arms_refused_before_socket_or_health(self):
        self.args.host = 'mock-prod'
        self.host.preflight.side_effect = lambda a: w.Host.preflight(self.host, a)
        for name in ('03_down_projection_default_control', '06_down_projection_table_on', '07_wave64'):
            with self.subTest(arm=name), patch.object(w.os, 'uname', return_value=SimpleNamespace(nodename='mock-prod')):
                path = w.ARM_RECORDS / f'{name}.config.json'
                self.args.arm = [(path, w.ARM_ENGINE_SHA)]
                with self.assertRaisesRegex(RuntimeError, 'UNPROVEN_ARM_BOOT_BINDING'):
                    w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.host.health.assert_not_called()
        self.host.launch.assert_not_called()

    def trial_fixture(self):
        src = self.tmp / 'arm.json'
        cfg = {'exe': '/fixture/strata', 'host': '127.0.0.1', 'port': 8009,
               'expert_helper_socket': str(w.SOCKETS[0]), 'expert_helper_socket2': str(w.SOCKETS[1])}
        src.write_text(json.dumps(cfg))
        record = {'effective_args': ['--expert-helper-socket', str(w.SOCKETS[0]),
                                     '--expert-helper-socket2', str(w.SOCKETS[1])]}
        raw, argv = w.trial_config(src, cfg, record)
        return src, raw, argv

    def test_trial_copy_changes_only_socket_bytes(self):
        src, raw, argv = self.trial_fixture()
        for trial, prod in zip(w.TRIAL_SOCKETS, w.SOCKETS):
            raw = raw.replace(str(trial).encode(), str(prod).encode())
        self.assertEqual(raw, src.read_bytes())
        self.assertEqual(argv[1], '--serve')

    def test_historical_launcher_refused(self):
        _, raw, argv = self.trial_fixture()
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: unapproved launcher'):
            w.require_trial_sockets(w.ARM_LAUNCH, json.loads(raw), argv)

    def test_changed_launcher_wiring_refused(self):
        _, raw, argv = self.trial_fixture()
        for old in ('--socket "$SOCKET" --socket', '--socket2 "$SOCKET2"',
                    '--lock "$ROOT/run/trial-spill40.lock"'):
            changed = w.TRIAL_LAUNCH.read_text().replace(old, '--wrong')
            with self.subTest(old=old), patch.object(w, 'digest', return_value=w.TRIAL_LAUNCH_SHA), \
                 patch.object(Path, 'read_text', return_value=changed):
                with self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: supervisor/helper'):
                    w.require_trial_sockets(w.TRIAL_LAUNCH, json.loads(raw), argv)

    def test_changed_config_socket_refused(self):
        _, raw, argv = self.trial_fixture()
        for key in ('expert_helper_socket', 'expert_helper_socket2'):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: engine config'):
                w.require_trial_sockets(w.TRIAL_LAUNCH, {**json.loads(raw), key: '/wrong'}, argv)

    def test_changed_argv_socket_refused(self):
        _, raw, argv = self.trial_fixture()
        for flag in ('--expert-helper-socket', '--expert-helper-socket2'):
            changed = argv.copy()
            changed[changed.index(flag)+1] = '/wrong'
            with self.subTest(flag=flag), self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: effective engine'):
                w.require_trial_sockets(w.TRIAL_LAUNCH, json.loads(raw), changed)

    def test_wrong_port_refused(self):
        _, raw, argv = self.trial_fixture()
        for change in ({'port': 8019}, {'host': '0.0.0.0'}):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: HTTP'):
                w.require_trial_sockets(w.TRIAL_LAUNCH, {**json.loads(raw), **change}, argv)
        altered = w.TRIAL_LAUNCH.read_text().replace('--port "$PORT"', '--port 8019')
        with patch.object(w, 'digest', return_value=w.TRIAL_LAUNCH_SHA), patch.object(Path, 'read_text', return_value=altered):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: HTTP'):
                w.require_trial_sockets(w.TRIAL_LAUNCH, json.loads(raw), argv)

    def test_socket_gate_precedes_stop(self):
        self.args.host = 'mock-prod'
        self.host.preflight.side_effect = lambda a: w.Host.preflight(self.host, a)
        with patch.object(w.os, 'uname', return_value=SimpleNamespace(nodename='mock-prod')), \
             patch.object(w, 'load_arm', side_effect=lambda *_: self.trial_fixture()), \
             patch.object(w, 'TRIAL_LAUNCH_SHA', '0'*64):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH'):
                w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.host.health.assert_not_called()

    def quiet_fixture(self):
        self.addCleanup(patch.stopall)
        patch.object(w, 'STATE', self.tmp / 'prod-supervisor.json').start()
        patch.object(w, 'TRIAL_STATE', self.tmp / 'trial-supervisor.json').start()
        patch.object(w, 'PROD_LOCK', self.tmp / 'prod.lock').start()
        patch.object(w, 'TRIAL_LOCK', self.tmp / 'trial.lock').start()
        patch.object(w, 'SOCKETS', (self.tmp/'prod-a.sock', self.tmp/'prod-b.sock')).start()
        patch.object(w, 'TRIAL_SOCKETS', (self.tmp/'trial-a.sock', self.tmp/'trial-b.sock')).start()

    def refuses_after_stop(self, refusal):
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        self.host.stop_once.assert_called_once()
        self.host.restore.assert_called_once()
        self.host.launch.assert_not_called()
        self.assertIn(refusal, (self.args.out / 'window-result.json').read_text())

    def test_busy_port_after_stop_restores(self):
        self.host.port_free.side_effect = None
        self.host.port_free.return_value = False
        self.refuses_after_stop('REFUSE_PREBOOT_PORT_BUSY')

    def test_dangling_socket_refuses_before_stop(self):
        self.quiet_fixture()
        self.host.trial_lane_absence.side_effect = lambda: w.Host.trial_lane_absence(self.host)
        w.TRIAL_SOCKETS[1].symlink_to(self.tmp/'nonexistent')
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_STALE_TRIAL_ARTIFACT: .*trial-b.sock'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_leftover_state_and_lock_refuse_before_stop(self):
        self.quiet_fixture()
        self.host.trial_lane_absence.side_effect = lambda: w.Host.trial_lane_absence(self.host)
        w.TRIAL_STATE.write_text('{}')
        w.TRIAL_LOCK.touch()
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_STALE_TRIAL_ARTIFACT: .*trial-supervisor.json, .*trial.lock'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.assertTrue(w.TRIAL_STATE.exists() and w.TRIAL_LOCK.exists())

    def test_unverified_inspection_restores(self):
        self.host.port_free.side_effect = OSError('mock inspection unavailable')
        self.refuses_after_stop('REFUSE_PREBOOT_QUIET_INSPECTION')

    def test_orphan_stack_restores(self):
        self.host.stack_clear.side_effect = None
        self.host.stack_clear.return_value = False
        self.refuses_after_stop('REFUSE_PREBOOT_STACK_LIVE')

    def test_stateful_window(self):
        self.assertFalse(self.host.port_free())
        self.host.stop_once.side_effect = lambda before: w.Host.stop_once(self.host, before)
        self.host.environment = {}

        def approved_stop(argv, **kwargs):
            self.assertEqual(argv, [str(w.STOP)])
            self.assertFalse((self.args.out / 'preboot-quiet.json').exists())
            self.assertEqual(self.phase, 'live')
            self.phase = 'quiet'

        def verify_quiet(before):
            self.assertIs(before, self.before)
            self.assertTrue(self.host.port_free())

        self.host.quiet.side_effect = verify_quiet
        with patch.object(w, 'owner', return_value=(self.before['state'], self.before['live'])), \
             patch.object(w, 'consume_restore_approval'), \
             patch.object(w.subprocess, 'run', side_effect=approved_stop) as stop:
            self.assertEqual(w.execute_window(self.host, self.args), 0)
        self.assertEqual(self.phase, 'restored')
        stop.assert_called_once()
        self.host.quiet.assert_called_once()
        self.host.end_supervisor.assert_not_called()
        self.host.restore.assert_called_once()
        receipt = json.loads((self.args.out / 'preboot-quiet.json').read_text())
        self.assertTrue(receipt['port_free'])
        self.assertIs(receipt['stack_clear'], True)
        self.assertEqual(set(receipt['production_artifacts']), set(map(str, (*w.SOCKETS[:2], w.STATE, w.PROD_LOCK))))
        self.assertEqual(set(receipt['legacy_socket_observations']), set(map(str, w.SOCKETS[2:])))
        self.assertNotIn('trial_absence', receipt)
        self.assertTrue(receipt['production_artifacts'][str(w.PROD_LOCK)]['residual'])

    def test_mismatched_quiet_receipt_restores(self):
        original = w.require_quiet_receipt
        def corrupt(path, data):
            w.write_json(path, {**data, 'port_free': False})
            original(path, data)
        with patch.object(w, 'require_quiet_receipt', side_effect=corrupt):
            self.refuses_after_stop('REFUSE_PREBOOT_QUIET_RECEIPT')

    def test_quiet_receipt_requires_stack_clear(self):
        path = self.tmp / 'preboot-quiet.json'
        self.phase = 'quiet'
        receipt = w.Host.preboot_quiet(self.host, self.before)
        receipt['stack_clear'] = False
        w.write_json(path, receipt)
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_PREBOOT_QUIET_RECEIPT'):
            w.require_quiet_receipt(path, receipt)

    def test_quiet_receipt_requires_legacy_drain(self):
        path = self.tmp / 'preboot-quiet.json'
        self.phase = 'quiet'
        receipt = w.Host.preboot_quiet(self.host, self.before)
        receipt['legacy_socket_observations'][str(w.SOCKETS[2])]['drained'] = False
        w.write_json(path, receipt)
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_PREBOOT_QUIET_RECEIPT'):
            w.require_quiet_receipt(path, receipt)

    def check_identity_refusal(self, lane, refusal, *, port=8009, healthy=True, unpinned=False):
        cfg = self.tmp / 'fixture-config.json'
        elog = self.tmp / 'engine.log'
        elog.touch()
        socks = w.TRIAL_SOCKETS if lane == 'ARM' else w.SOCKETS[:2]
        x, y = map(str, socks)
        cfg.write_text(json.dumps({'exe': '/fixture/strata', 'log': str(elog), 'host': '127.0.0.1',
                                   'port': port, 'expert_helper_socket': x, 'expert_helper_socket2': y}))
        config_sha = '0'*64 if unpinned else w.digest(cfg)
        arm = replace(self.arm, path=cfg, sha=config_sha) if lane == 'ARM' else None
        launcher = w.TRIAL_LAUNCH if arm else w.LAUNCH
        lock = w.TRIAL_LOCK if arm else w.PROD_LOCK
        sup = ['--config', str(cfg), '--launcher', str(launcher), '--lock', str(lock),
               '--state', str(w.TRIAL_STATE if arm else w.STATE), '--socket', x, '--socket', y]
        data = {'state': 'attached', 'generation': 1, 'attached_at': 2, 'engine_stderr_log': str(elog)}
        for n, peer in enumerate(('engine', 'helper', 'server'), 901):
            data.update({peer + '_pid': n, peer + '_start': '4'})
        argv = {901: ['/fixture/strata', '--serve', '--expert-helper-socket', x, '--expert-helper-socket2', y],
                902: ['helper', '--socket', x, '--socket2', y], 903: ['python', 'server.py', '--port', '8009']}
        self.host.launch_started_at = 1
        self.host.listener_owned.return_value = {'pid': 903}
        self.host.health.side_effect = lambda: w.Host.health(self.host)
        self.host.request.return_value = (200 if healthy else 404, {'loaded': healthy}, '', 0)
        with patch.object(w, 'RESTORE_CONFIG', cfg), patch.object(w, 'RESTORE_CONFIG_SHA', config_sha), \
             patch.object(w, 'owner', return_value=(data, (900, '4', sup))), \
             patch.object(w, 'ticks', return_value='4'), patch.object(w, 'cmdline', side_effect=argv.__getitem__), \
             patch.object(w, 'digest', return_value='f'*64):
            with self.assertRaisesRegex(RuntimeError, refusal):
                w.Host.identity(self.host, arm, self.tmp, SimpleNamespace(pid=900), data)
        self.assertFalse((self.tmp / (lane.lower() + '-identity.json')).exists())

    def test_wrong_live_engine_digest_refuses_before_any_leg(self):
        self.check_identity_refusal('ARM', 'REFUSE_ARM_IDENTITY: live engine digest mismatch')

    def test_wrong_restore_binary_refuses_identity(self):
        self.check_identity_refusal('RESTORE', 'REFUSE_RESTORE_IDENTITY: live engine digest mismatch')

    def test_live_config_port_wins_over_digest(self):
        self.check_identity_refusal('ARM', 'REFUSE_TRIAL_SOCKET_MISMATCH: live config HTTP', port=8019, unpinned=True)

    def test_live_health_path_wins_over_digest(self):
        self.check_identity_refusal('ARM', 'REFUSE_TRIAL_SOCKET_MISMATCH: .* /health', healthy=False, unpinned=True)
        self.host.request.assert_called_once_with(w.HEALTH)

    def test_missing_arm_receipt_refuses_before_leg(self):
        self.host.identity.side_effect = None
        self.host.identity.return_value = {}
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        self.host.grade.assert_not_called()
        self.assertIn('REFUSE_ARM_IDENTITY_RECEIPT', (self.args.out / 'window-result.json').read_text())

    def test_wrong_restore_receipt_refuses(self):
        path = self.tmp / 'restore-identity.json'
        expected = self.fake_identity(None, self.tmp, None, None)
        w.write_json(path, {**expected, 'config_sha256': '0'*64})
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RESTORE_IDENTITY_RECEIPT: incomplete or changed evidence'):
            w.require_identity_receipt(path, expected, 'RESTORE')

    def test_plan_is_read_only(self):
        text = io.StringIO()
        with redirect_stdout(text), patch.object(w, 'Host') as host, patch.object(w, 'execute_window') as run, \
             patch.object(w.os, 'open', side_effect=AssertionError('PLAN opened a file descriptor')), \
             patch.object(Path, 'mkdir', side_effect=AssertionError('PLAN tried to mkdir')), \
             patch.object(w.subprocess, 'run', side_effect=AssertionError('PLAN tried to run a command')):
            self.assertEqual(w.main(SAMPLE), 0)
        host.assert_not_called()
        run.assert_not_called()
        output = text.getvalue()
        self.assertIn('PLAN ONLY', output)
        self.assertIn('4h 15m 00s', output)
        self.assertLess(output.index('01 Arm:'), output.index('02 Arm:'))
        self.assertEqual(output.count(str(w.STOP)), 1)
        self.assertIn('Restore once:', output)


    def test_production_residuals_and_live_bindings(self):
        self.quiet_fixture()
        w.STATE.write_text('{}')
        w.PROD_LOCK.touch()
        for path in w.SOCKETS:
            path.touch()
        header = 'Num RefCount Protocol Flags Type St Inode Path\n'
        real_read = Path.read_text
        def observe(path, *args, **kwargs):
            if path == Path('/proc/net/unix'):
                return unix[0]
            return real_read(path, *args, **kwargs)
        unix = [header]
        with patch.object(Path, 'read_text', observe), patch.object(w, 'ticks', return_value=None), \
             patch.object(w, 'owner', return_value=({'supervisor_pid': 71}, None)):
            artifacts, supervisors = w.Host.production_drain(self.host, self.before)
            self.assertTrue(all(row['drained'] and row['residual'] for row in artifacts.values()))
            self.assertTrue(supervisors[0]['gone'])
            for endpoint in w.SOCKETS:
                unix[0] = header + f'000 1 0 00010000 0001 01 123 {endpoint}\n'
                with self.subTest(endpoint=endpoint), self.assertRaisesRegex(RuntimeError, 'REFUSE_PRODUCTION_SOCKET_LIVE'):
                    w.Host.production_drain(self.host, self.before)
        self.assertTrue(all(path.exists() for path in (*w.SOCKETS, w.STATE, w.PROD_LOCK)))

    def check_drain_refusal(self, message, *, found_ticks=None, state_pid=71, owner_live=None):
        self.quiet_fixture()
        w.STATE.touch()
        with patch.object(Path, 'read_text', return_value='Num RefCount Protocol Flags Type St Inode Path\n'), \
             patch.object(w, 'ticks', side_effect=lambda pid: (found_ticks or {}).get(pid)), \
             patch.object(w, 'owner', return_value=({'supervisor_pid': state_pid}, owner_live)):
            with self.assertRaisesRegex(RuntimeError, message):
                w.Host.production_drain(self.host, self.before)

    def test_recorded_supervisor_live_refuses(self):
        self.check_drain_refusal('original PID/start still live', found_ticks={71: '80'})

    def test_recorded_peer_live_refuses(self):
        self.check_drain_refusal('REFUSE_PREBOOT_PEER_LIVE', found_ticks={72: '81'})

    def test_residual_state_live_owner_refuses(self):
        self.check_drain_refusal('residual production state has a live owner', owner_live=(500, '5', []))

    def test_residual_state_changed_owner_refuses(self):
        self.check_drain_refusal('REFUSE_PRODUCTION_STATE_CHANGED', state_pid=500)

    def test_restore_cannot_bind_residual_socket(self):
        remaining = self.tmp / 'production.sock'
        remaining.symlink_to(self.tmp / 'missing')
        with self.assertRaisesRegex(RuntimeError, 'RESTORE_SOCKET_PATH_BLOCKED'):
            w.require_restore_paths((remaining,))
        self.assertTrue(remaining.is_symlink())

    def test_changed_prestop_owner_never_invokes_stop(self):
        self.host.stop_used = False
        with patch.object(w, 'owner', return_value=(self.before['state'], None)), patch.object(w.subprocess, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_PRESTOP_OWNER_CHANGED'):
                w.Host.stop_once(self.host, self.before)
        run.assert_not_called()
        self.assertFalse(self.host.stop_used)

    def test_surviving_fastest_launcher_breaks_quiet(self):
        self.host.supervisor_rows.return_value = []
        self.host.port_free.side_effect = None
        self.host.port_free.return_value = True
        self.host.stack_clear.side_effect = lambda: w.Host.stack_clear(self.host)
        with patch.object(Path, 'glob', return_value=[Path('/proc/300')]), \
             patch.object(w, 'cmdline', return_value=['bash', str(w.LAUNCH), '--pair-child']):
            with self.assertRaisesRegex(RuntimeError, 'live serving process'):
                w.Host.quiet(self.host, self.before)

    def test_fixed_timing_arguments_refused(self):
        for flag, value in (('--cutoff-hours','4'), ('--reserve-minutes','44')):
            buf = io.StringIO()
            with self.subTest(flag=flag), patch.object(w.sys, 'stderr', buf), self.assertRaises(SystemExit) as exc:
                w.parse(SAMPLE + [flag, value])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn('REFUSE_WINDOW_TIMING', buf.getvalue())

    def test_fixed_timing_programmatic_override_refused(self):
        self.args.cutoff_hours = 4
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_WINDOW_TIMING'):
            w.execute_window(self.host, self.args)
        self.host.preflight.assert_not_called()

    def check_live_mismatch(self, part, number):
        x, y = map(str, w.TRIAL_SOCKETS)
        sup = ['--socket', x, '--socket', y]
        argv = {'helper': ['--socket', x, '--socket2', y],
                'engine': ['--expert-helper-socket', x, '--expert-helper-socket2', y],
                'server': ['--port', '8009']}
        cfg = {'expert_helper_socket': x, 'expert_helper_socket2': y, 'port': 8009, 'host': '127.0.0.1'}
        listener = {'pid': 9}
        endpoint = x if number == 1 else y
        if part in ('helper','engine'):
            argv[part][argv[part].index(endpoint)] = '/wrong'
        elif part == 'supervisor':
            sup[sup.index(endpoint)] = '/wrong'
        elif part == 'config':
            cfg['expert_helper_socket' + ('2' if number == 2 else '')] = '/wrong'
        elif part == 'server':
            argv['server'][-1] = '8019'
        elif part == 'address':
            cfg['host'] = '0.0.0.0'
        elif part == 'listener':
            listener = None
        with self.assertRaisesRegex(w.TrialSocketMismatch, 'REFUSE_TRIAL_SOCKET_MISMATCH'):
            w.require_live_lane(cfg, sup, argv, (x,y), listener, True)

    def test_live_supervisor_socket_1(self): self.check_live_mismatch('supervisor', 1)
    def test_live_supervisor_socket_2(self): self.check_live_mismatch('supervisor', 2)
    def test_live_helper_socket_1(self): self.check_live_mismatch('helper', 1)
    def test_live_helper_socket_2(self): self.check_live_mismatch('helper', 2)
    def test_live_engine_socket_1(self): self.check_live_mismatch('engine', 1)
    def test_live_engine_socket_2(self): self.check_live_mismatch('engine', 2)
    def test_live_config_socket_1(self): self.check_live_mismatch('config', 1)
    def test_live_config_socket_2(self): self.check_live_mismatch('config', 2)
    def test_live_server_port(self): self.check_live_mismatch('server', 1)
    def test_live_config_address(self): self.check_live_mismatch('address', 1)
    def test_live_listener_owner(self): self.check_live_mismatch('listener', 1)

    def test_peer_start_must_be_fresh(self):
        with patch.object(w, 'ticks', return_value='10'), self.assertRaisesRegex(RuntimeError, 'peer PID/start'):
            w.fresh_peer(55, '10', '10', '11')

    def test_boot_log_must_be_owned_by_peer(self):
        logs = self.tmp / 'logs'
        logs.mkdir()
        path = logs / 'server.log'
        path.write_text('not the peer log')
        fd = self.tmp / 'other.log'
        fd.touch()
        with patch.object(w, 'ROOT', self.tmp), \
             self.assertRaisesRegex(RuntimeError, 'inode does not match'):
            w.bound_log(path, fd, 0, None, set(), 0)


    def exercise_restore(self, fault=None):
        self.quiet_fixture()
        self.before['rows'] = [(w.STATE, self.before['state'], self.before['live'])]
        w.STATE.write_text('{}')
        w.PROD_LOCK.touch()
        for endpoint in w.SOCKETS[:2]:
            os.mknod(endpoint, w.stat.S_IFSOCK | 0o600)
        self.assertTrue(all(w.stat.S_ISSOCK(p.lstat().st_mode) for p in w.SOCKETS[:2]))
        history = self.tmp / 'production-events.log'
        delta = b'2026-12-17T12:00:00 gen 7 stopping: stop requested\n2026-12-17T12:00:01 gen 7 stopped: stop requested\n'
        history.write_bytes(self.before['history'] + (b'bad prefix\n' if fault == 'history' else delta))
        if fault == 'history':
            history.write_bytes(b'bad prefix\n' + delta)
        self.host.out.mkdir()
        quarantine = self.host.out / 'socket-quarantine'
        quarantine.mkdir(mode=0o700)
        self.host.stop_used = True
        self.host.restore_plan = {'directory': w.directory_identity(self.tmp.stat()),
                                  'quarantine': w.directory_identity(quarantine.stat()),
                                  'authorization': self.approval(),
                                  'nodes': {str(p): w.node_identity(p.lstat()) for p in w.SOCKETS[:2]},
                                  'authorization_sha256': 'a'*64}
        self.host.restore_actions = {}
        self.host.restore_process = None
        self.host.restore_launch_attempted = fault == 'relaunch'
        self.host.sent_restore_probe = fault == 'repeat'
        self.host.pending_arm = None
        self.phase = 'quiet'
        self.host.quiet.side_effect = lambda before: self.assertTrue(self.host.stack_clear())
        self.host.production_drain.side_effect = lambda before: w.Host.production_drain(self.host, before)
        self.host.record_restore_actions.side_effect = lambda: w.Host.record_restore_actions(self.host)
        self.host.apply_restore_disposition.side_effect = lambda before: w.Host.apply_restore_disposition(self.host, before)
        self.host.require_restore_owner.side_effect = lambda identity: w.Host.require_restore_owner(self.host, identity)
        self.host.listener_owned.return_value = {} if fault == 'owner' else {'pid': 300}
        self.host.health.side_effect = lambda: self.phase == 'restored' and fault != 'health'
        self.host.ready.return_value = {'generation': 1}

        def launch(*_):
            self.assertTrue(all(not p.exists() for p in w.SOCKETS[:2]))
            self.phase = 'restored'
            return Mock(pid=300)

        def identity(*args):
            val = self.fake_identity(*args)
            if fault == 'receipt':
                (self.host.out / 'restore-identity.json').write_text('{}')
            return val

        self.host.launch.side_effect = launch
        self.host.identity.side_effect = identity
        self.host.request.return_value = (200, {'choices': [{'message': {'content': 'ready'}}]}, '', 0)
        if fault == 'completion':
            self.host.request.return_value = (200, {'choices': []}, '', 0)
        if fault == 'replacement':
            w.SOCKETS[1].unlink()
            w.SOCKETS[1].touch()
        if fault == 'lock':
            lock = w.PROD_LOCK.open('rb')
            self.addCleanup(lock.close)
            w.fcntl.flock(lock, w.fcntl.LOCK_EX | w.fcntl.LOCK_NB)
        exchange = w.rename_socket_entry
        injected = {}
        replacement = w.SOCKETS[1]
        originals = {p: w.node_identity(p.lstat()) for p in w.SOCKETS[:2]}
        if fault in ('shared_group', 'group_unreadable', 'other_writable', 'owner_only_group'):
            self.tmp.chmod(0o777 if fault == 'other_writable' else 0o775)
            self.host.restore_plan['directory'] = w.directory_identity(self.tmp.stat())
        if fault == 'occupied_quarantine':
            (quarantine / 'unidentified').write_text('leave me')

        def replace_at_exchange(source, src, dest, dst, flags):
            if flags == w.RENAME_EXCHANGE and src == replacement.name and not injected:
                replacement.rename(self.tmp / 'original.socket')
                replacement.write_text('unidentified')
                injected.update(w.node_identity(replacement.lstat()))
            exchange(source, src, dest, dst, flags)

        exchange_errno = {'exchange_einval': errno.EINVAL, 'exchange_enosys': errno.ENOSYS}.get(fault)
        def fail_exchange(*_):
            w.ctypes.set_errno(exchange_errno)
            return -1

        fake_libc = SimpleNamespace(renameat2=Mock(side_effect=fail_exchange))
        cdll = patch.object(w.ctypes, 'CDLL', return_value=fake_libc) if exchange_errno else w.ExitStack()
        account = w.pwd.getpwuid(os.geteuid())
        gid = self.tmp.stat().st_gid
        group = SimpleNamespace(gr_name='fixture', gr_gid=gid, gr_mem=[account.pw_name])
        accounts = [account]
        if fault == 'shared_group':
            accounts.append(SimpleNamespace(pw_uid=os.geteuid()+1, pw_name='unapproved-writer', pw_gid=gid))
        if fault == 'owner_only_group':
            fault = None
        def get_group(_):
            if fault == 'group_unreadable':
                raise OSError('mock group database unavailable')
            return group

        read_text = Path.read_text
        def read_receipt(path, *args, **kwargs):
            if path == self.host.out / 'preboot-quiet.json' and fault == 'quiet_read':
                raise OSError('mock read failure')
            return read_text(path, *args, **kwargs)

        if fault == 'quiet_write':
            (self.host.out / 'preboot-quiet.json').mkdir()
        with cdll, patch.object(Path, 'read_text', read_receipt), \
             patch.object(w, 'rename_socket_entry', side_effect=replace_at_exchange if fault == 'capture_race' else exchange) as moved, \
             patch.object(w.os, 'unlink', wraps=os.unlink) as removed, \
             patch.object(w.grp, 'getgrgid', side_effect=get_group), \
             patch.object(w.pwd, 'getpwall', return_value=accounts), \
             patch.object(w, 'HISTORY', history), patch.object(w, 'unix_bindings', return_value=[]), \
             patch.object(w, 'ticks', return_value=None), \
             patch.object(w, 'owner', return_value=({'supervisor_pid': 71}, None)), \
             patch.object(w.time, 'sleep', side_effect=RuntimeError('mock recovery hold')):
            if fault:
                with self.assertRaisesRegex(RuntimeError, {'repeat': 'second recovery completion',
                                                            'completion': 'single restore completion'}.get(fault, 'mock recovery hold')):
                    w.Host.restore(self.host, self.before, w.time.monotonic() + 10)
            else:
                w.Host.restore(self.host, self.before, w.time.monotonic() + 10)
        if fault in ('lock', 'replacement', 'relaunch', 'quiet_read', 'quiet_write'):
            self.assertTrue(all(p.exists() for p in w.SOCKETS[:2]))
            self.host.launch.assert_not_called()
        if fault == 'capture_race':
            self.assertEqual(replacement.read_text(), 'unidentified')
            self.assertEqual(w.node_identity(replacement.lstat()), injected)
            self.assertEqual(w.node_identity(w.SOCKETS[0].lstat()), originals[w.SOCKETS[0]])
            self.assertEqual(w.node_identity((self.tmp / 'original.socket').lstat()), originals[replacement])
            self.assertEqual({p.name for p in quarantine.iterdir()}, {p.name for p in w.SOCKETS[:2]})
            self.assertTrue(all(p.stat().st_size == 0 and p.is_file() for p in quarantine.iterdir()))
            actions = json.loads((self.host.out / 'restore-socket-disposition.json').read_text())['actions']
            for path in w.SOCKETS[:2]:
                self.assertEqual(actions[str(path)]['exchanges'], ['exchanged', 'exchanged_back'])
            removed.assert_not_called()
            self.host.launch.assert_not_called()
        if exchange_errno:
            fake_libc.renameat2.assert_called_once()
            self.assertEqual(fake_libc.renameat2.call_args.args[-1], w.RENAME_EXCHANGE)
            self.assertEqual({p: w.node_identity(p.lstat()) for p in w.SOCKETS[:2]}, originals)
            self.assertTrue(all(p.is_file() and p.stat().st_size == 0 for p in quarantine.iterdir()))
            removed.assert_not_called()
            self.host.launch.assert_not_called()
        if fault in ('replacement', 'shared_group', 'group_unreadable', 'other_writable', 'occupied_quarantine'):
            moved.assert_not_called()
            removed.assert_not_called()
            self.host.launch.assert_not_called()
            if fault == 'shared_group':
                evidence = json.loads((self.host.out / 'restore-socket-control.json').read_text())
                self.assertIn('unapproved-writer', evidence['source']['group']['primary_members'])
            if fault == 'occupied_quarantine':
                self.assertEqual(sorted(p.name for p in quarantine.iterdir()), ['unidentified'])
                self.assertEqual((quarantine / 'unidentified').read_text(), 'leave me')
            if fault == 'replacement':
                self.assertTrue(w.SOCKETS[1].is_file())
                self.assertEqual(w.node_identity(w.SOCKETS[0].lstat()), originals[w.SOCKETS[0]])
                actions = json.loads((self.host.out / 'restore-socket-disposition.json').read_text())['actions']
                self.assertEqual(actions[str(w.SOCKETS[1])]['observed_at_source'], w.node_identity(w.SOCKETS[1].lstat()))
        if fault not in (None, 'completion'):
            self.host.request.assert_not_called()
        else:
            self.host.request.assert_called_once()
        if not fault:
            self.host.launch.assert_called_once()
            self.assertTrue(w.STATE.exists() and w.PROD_LOCK.exists())
            receipt = json.loads((self.host.out / 'restore-completion.json').read_text())
            self.assertEqual(set(receipt['socket_disposition']), set(map(str, w.SOCKETS[:2])))
            for row in receipt['socket_disposition'].values():
                self.assertEqual((row['node'], row['action']), ('socket', 'unlinked'))
                self.assertIn('authorized', row['reason'])
        return self.host.note

    def test_stateful_restore_with_both_residual_sockets(self):
        self.exercise_restore()

    def test_recovery_without_accepted_receipt_preserves_nodes(self):
        self.assertIn('REFUSE_PREBOOT_QUIET_RECEIPT', str(self.exercise_restore('quiet_read').call_args))

    def test_recovery_receipt_write_failure_preserves_nodes(self):
        self.assertIn('REFUSE_PREBOOT_QUIET_RECEIPT', str(self.exercise_restore('quiet_write').call_args))

    def test_capture_race_returns_unidentified_inode_to_original_path(self):
        note = str(self.exercise_restore('capture_race').call_args)
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED: exchange captured an unidentified replacement', note)

    def test_exchange_einval_holds_without_unlink(self):
        note = str(self.exercise_restore('exchange_einval').call_args)
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED: renameat2 flags=2', note)
        self.assertIn(f'Errno {errno.EINVAL}', note)

    def test_exchange_enosys_holds_without_unlink(self):
        note = str(self.exercise_restore('exchange_enosys').call_args)
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED: renameat2 flags=2', note)
        self.assertIn(f'Errno {errno.ENOSYS}', note)

    def test_owner_only_group_allows_cleanup(self):
        self.exercise_restore('owner_only_group')
        proof = json.loads((self.host.out / 'restore-socket-control.json').read_text())
        self.assertEqual(proof['source']['group']['members'], [w.pwd.getpwuid(os.geteuid()).pw_name])
        self.assertEqual(w.stat.S_IMODE(proof['source']['mode']), 0o775)

    def test_group_primary_member_refuses_without_capture(self):
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED', str(self.exercise_restore('shared_group').call_args))

    def test_unreadable_group_refuses_without_capture(self):
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED', str(self.exercise_restore('group_unreadable').call_args))

    def test_other_writable_directory_refuses_without_capture(self):
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED', str(self.exercise_restore('other_writable').call_args))

    def test_occupied_quarantine_refuses_without_capture(self):
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED: unexpected quarantine entries',
                      str(self.exercise_restore('occupied_quarantine').call_args))

    def test_restore_refuses_replaced_residual(self):
        self.assertIn('unidentified residual', str(self.exercise_restore('replacement').call_args))

    def test_restore_refuses_held_production_lock(self):
        self.assertIn('REFUSE_PRODUCTION_LOCK_HELD', str(self.exercise_restore('lock').call_args))

    def test_restore_refuses_changed_owner(self):
        self.assertIn('RESTORE_OWNER_CHANGED', str(self.exercise_restore('owner').call_args))

    def test_restore_health_precedes_completion(self):
        self.assertIn('RESTORE_HEALTH_UNVERIFIED', str(self.exercise_restore('health').call_args))

    def test_restore_rereads_written_receipt(self):
        self.assertIn('REFUSE_RESTORE_IDENTITY_RECEIPT', str(self.exercise_restore('receipt').call_args))

    def test_restore_requires_history_prefix(self):
        self.assertIn('generation history lost', str(self.exercise_restore('history').call_args))

    def test_restore_does_not_launch_twice(self):
        self.assertIn('no second launch', str(self.exercise_restore('relaunch').call_args))

    def test_restore_does_not_send_twice(self):
        self.exercise_restore('repeat')

    def test_restore_requires_successful_completion(self):
        self.exercise_restore('completion')

    def test_prestop_peer_change_refuses(self):
        self.args.expected_live_config = self.tmp / 'approved.json'
        self.args.expected_live_config.touch()
        self.host.health.return_value = True
        self.before['live'][2].extend(['--config', str(self.args.expected_live_config)])
        self.host.supervisor_rows.return_value = [(w.STATE, self.before['state'], self.before['live'])]
        self.host.live_production.side_effect = lambda args: w.Host.live_production(self.host, args)
        pid = self.before['state']['server_pid']
        with patch.object(w, 'ticks', side_effect=lambda p: '81' if p == pid else None), \
             patch.object(w, 'cmdline', return_value=['--config', str(self.args.expected_live_config)]), \
             patch.object(w.subprocess, 'run', return_value=SimpleNamespace(stdout=f'LISTEN 0 0 127.0.0.1:8009 *:* users:((x,pid={pid},fd=3))')):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_PRESTOP_PEER_CHANGED'):
                w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_restore_authorization_required_before_stop(self):
        self.host.prepare_restore.side_effect = lambda args, before: w.Host.prepare_restore(self.host, args, before)
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RESTORE_DISPOSITION: missing or invalid owner authorization') as exc:
            w.execute_window(self.host, self.args)
        for path in w.SOCKETS[:2]:
            self.assertIn(str(path), str(exc.exception))
        self.host.stop_once.assert_not_called()

    def write_approval(self, *, proof_key=None, **changes):
        self.args.window_id = 'a'*32
        self.args.restore_disposition = self.tmp / 'approval.json'
        record = {**self.approval(), **changes}
        proof_key = self.test_key if proof_key is None else proof_key
        mac = hmac.digest(bytes.fromhex(proof_key), w.APPROVAL_DOMAIN + w.canonical_approval(record), 'sha256').hex()
        w.write_json(self.args.restore_disposition, {'approval': record, 'hmac_sha256': mac})
        self.args.restore_disposition.chmod(0o600)
        return record

    def test_restore_authorization_names_exact_paths(self):
        record = self.write_approval()
        self.assertEqual(w.read_restore_disposition(self.args, self.args.out, self.before, self.test_key)[1], record)
        self.write_approval(paths={**record['paths'], '/unidentified': 'unlink_if_pinned_socket_is_drained'})
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RESTORE_DISPOSITION'):
            w.read_restore_disposition(self.args, self.args.out, self.before, self.test_key)

    def check_approval_refusal(self, code, **changes):
        self.write_approval(**changes)
        self.host.prepare_restore.side_effect = lambda args, before: w.Host.prepare_restore(self.host, args, before)
        with self.assertRaisesRegex(RuntimeError, code):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_expired_approval_refuses(self):
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_EXPIRED', expires_unix=1)

    def test_other_window_approval_refuses(self):
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_WINDOW', window_id='b'*32)

    def test_stale_generation_approval_refuses(self):
        production = self.approval()['production']
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_GENERATION', production={**production, 'generation': 6})

    def test_control_attestation_is_informational(self):
        record = self.write_approval(exclusive_socket_control=None)
        self.assertEqual(w.read_restore_disposition(self.args, self.args.out, self.before, self.test_key)[1], record)

    def test_self_issued_approval_cannot_stop(self):
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_ISSUANCE', proof_key='f'*64)

    def test_caller_selected_key_cannot_stop(self):
        self.host.approval_key = 'f'*64
        self.check_approval_refusal('key does not match the operator-controlled commitment', proof_key='f'*64)

    def test_missing_operator_key_cannot_stop(self):
        self.host.approval_key = ''
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_ISSUANCE')

    def test_approval_replay_refuses_before_second_stop(self):
        record = self.write_approval()
        self.host.restore_plan['authorization'] = record
        self.host.environment = {}
        with patch.object(w, 'RUN', self.tmp), \
             patch.object(w, 'owner', return_value=(self.before['state'], self.before['live'])), \
             patch.object(w.subprocess, 'run') as stop:
            w.Host.stop_once(self.host, self.before)
            self.host.stop_used = False
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_RESTORE_DISPOSITION_REPLAY'):
                w.Host.stop_once(self.host, self.before)
            stop.assert_called_once()

    def check_unverified_lock(self, module, name, error):
        path = self.tmp / 'probe.lock'
        path.touch()
        expected = w.node_identity(path.lstat())
        with patch.object(module, name, side_effect=error), self.assertRaisesRegex(RuntimeError, 'REFUSE_PRODUCTION_LOCK_UNVERIFIED'):
            w.lock_drain(path, expected)

    def test_lock_open_error_unverified(self):
        self.check_unverified_lock(w.os, 'open', OSError(errno.EACCES, 'open denied'))

    def test_lock_stat_error_unverified(self):
        self.check_unverified_lock(w.os, 'fstat', OSError(errno.EIO, 'stat failed'))

    def test_lock_flock_error_unverified(self):
        self.check_unverified_lock(w.fcntl, 'flock', OSError(errno.EIO, 'flock failed'))

    def test_benchmark_initialization_failure_precedes_stop(self):
        self.host.prepare_benchmark.side_effect = lambda *args: w.Host.prepare_benchmark(self.host, *args)
        with patch.object(w, 'probe_log_birth_time'), patch.object(w, 'load_pack_counter', side_effect=ImportError('mock dependency')):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_BENCHMARK_INIT: mock dependency'):
                w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_stale_renamed_or_hardlinked_log_refused(self):
        logs = self.tmp / 'logs'
        logs.mkdir()
        old = logs / 'old.log'
        old.write_bytes(b'old bytes')
        target = logs / 'new.log'
        with patch.object(w, 'ROOT', self.tmp), patch.object(w, 'file_birth_time', return_value=100):
            prior = w.log_inventory()
            os.link(old, target)
            with self.assertRaisesRegex(RuntimeError, 'stale or replaced boot log'):
                w.bound_log(target, target, 0, None, prior, 50)
            target.unlink()
            old.rename(target)
            with self.assertRaisesRegex(RuntimeError, 'stale or replaced boot log'):
                w.bound_log(target, target, 0, None, prior, 50)
            with patch.object(w, 'file_birth_time', return_value=10):
                with self.assertRaisesRegex(RuntimeError, 'stale or replaced boot log'):
                    w.bound_log(target, target, 0, None, set(), 50)

    def test_receipt_refuses_changed_process_inode(self):
        path = self.tmp / 'restore-identity.json'
        identity = self.fake_identity(None, self.tmp, None, None)
        self.files.return_value = {'engine': {'executable': {'device': 1, 'inode': 9}}}
        with self.assertRaisesRegex(RuntimeError, 'live process file identity changed'):
            w.require_identity_receipt(path, identity, 'RESTORE')

class LegDriverTests(unittest.TestCase):
    def test_duplicate_dispatch_refused(self):
        used = set()
        leg.claim_leg('warmup', used, {'temperature': 1.0})
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_REPEAT'):
            leg.claim_leg('warmup', used, {'temperature': 1.0})

    def test_non_speed_dispatch_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_TEMPERATURE'):
            leg.claim_leg('warmup', set(), {'temperature': 0.0})

    def drive(self, change=None):
        used, graded = set(), []
        model = SimpleNamespace(FASTEST_ARM='fastest')
        def record(_, variant):
            (name,) = model.LEG_NAMES
            self.assertEqual(graded, list(leg.LEG_NAMES[:leg.LEG_NAMES.index(name)]))
            self.assertEqual(variant, 'fastest' if name == 'warmup' else None)
            leg.claim_leg(name, used, {'temperature': 1.0})
            return [{'leg': name if change != 'record' else 'wrong'}]
        model.run_legs = record
        def grade(name):
            graded.append(name)
            if change == 'set' and name == leg.LEG_NAMES[-1]:
                used.remove(name)
        with patch.object(leg.time, 'sleep'):
            return leg.drive_legs(model, None, lambda: None, grade, used, lambda _: None, lambda _: (True,''))

    def test_driver_owns_five_legs_and_grades_warmup_first(self):
        self.assertEqual(tuple(row['leg'] for row in self.drive()), leg.LEG_NAMES)

    def test_wrong_archived_leg_record_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_RECORD'):
            self.drive('record')

    def test_incomplete_leg_set_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_SET'):
            self.drive('set')


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.good = {'temperature': 1.0, 'messages': [{'role': 'user', 'content': 'good'}]}
        self.bad = {'temperature': 1.0, 'messages': [{'role': 'user', 'content': 'changed'}]}
        self.hash = lambda x: hashlib.sha256(prompt.canonical(x)).hexdigest()
        mock = patch.object(prompt, 'MESSAGES_SHA', self.hash(self.good['messages']))
        mock.start()
        self.addCleanup(mock.stop)
        self.count = Mock(return_value=154734)
        self.send = Mock(return_value=(200, {}, '', 0))

    def check_driver_refusal(self, bodies):
        host = Mock(spec=w.Host)
        host.request = self.send
        def leg_sends(_archived, _arm, _output, _identity, _check, wire, _health):
            for body in bodies:
                # Give even the mutated fixture a matching speed-body pin. Only the
                # historical messages comparison being tested can refuse it.
                with patch.object(prompt, 'SPEED_BODY_SHA', self.hash(body)):
                    status, _, error, _ = wire(body)
                    if status is None:
                        raise RuntimeError(error)
        host.recorders = {None: object()}
        host.pack_count = self.count
        with patch.object(w, 'bind', side_effect=leg_sends):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_PROMPT_MESSAGES_DIGEST'):
                w.Host.grade(host, None, None, None, None, w.time.monotonic() + 30)

    def test_first_leg_messages_refused(self):
        self.check_driver_refusal([self.bad])
        self.send.assert_not_called()
        self.count.assert_not_called()

    def test_second_leg_messages_refused(self):
        self.check_driver_refusal([self.good, self.bad])
        self.send.assert_called_once()
        self.count.assert_called_once_with(self.good)
        self.assertEqual(self.send.call_args.args[1], prompt.canonical(self.good))

    def test_speed_body_digest_refused(self):
        with patch.object(prompt, 'SPEED_BODY_SHA', '0'*64), self.assertRaisesRegex(RuntimeError, 'REFUSE_SPEED_BODY_DIGEST'):
            prompt.dispatch(self.good, speed=True, count=self.count, send=self.send)
        self.send.assert_not_called()

    def test_temperature_zero_does_not_get_speed_pin(self):
        body = {**self.good, 'temperature': 0.0}
        with patch.object(prompt, 'SPEED_BODY_SHA', '0'*64):
            prompt.dispatch(body, speed=False, count=self.count, send=self.send)
        self.send.assert_called_once_with(prompt.canonical(body))

    def test_wrong_rendered_count_refused_separately(self):
        self.count.return_value = 154733
        with patch.object(prompt, 'SPEED_BODY_SHA', self.hash(self.good)), self.assertRaisesRegex(RuntimeError, 'REFUSE_RENDERED_TOKEN_COUNT'):
            prompt.dispatch(self.good, speed=True, count=self.count, send=self.send)
        self.count.assert_called_once_with(self.good)
        self.send.assert_not_called()

    def test_hashed_bytes_are_http_request_data(self):
        host = Mock(spec=w.Host)
        host.http = MagicMock()
        response = host.http.open.return_value.__enter__.return_value
        response.status, response.read.return_value = 200, b'{}'
        with patch.object(w.signal, 'signal'), patch.object(w.signal, 'setitimer'), \
             patch.object(prompt, 'SPEED_BODY_SHA', self.hash(self.good)):
            prompt.dispatch(self.good, speed=True, count=self.count,
                            send=lambda wire: w.Host.request(host, w.CHAT, wire))
        self.assertEqual(host.http.open.call_args.args[0].data, prompt.canonical(self.good))

if __name__ == '__main__':
    if sys.argv[1:] == ['--collect-only']:
        for suite in unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]):
            for test in suite:
                print(test.id())
    elif sys.argv[1:] == ['--sample-plan']:
        print(w.plan(w.parse(SAMPLE)))
    else:
        unittest.main(verbosity=2)
